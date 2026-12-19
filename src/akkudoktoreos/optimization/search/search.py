"""Device by device search: passes over the devices, pair moves, guard, start plans, events.

The search starts from a plan and improves it by moves. A move re-plans one device (or a pair)
against the plans of the others. The plan of a move is built with an approximate evaluation
(``moves``), but it is taken only if the exact objective of the whole plan falls: that is the
guard. The objective of the current plan therefore never rises, and the result is never worse
than the start plan. Everything is deterministic.
"""

import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np
from loguru import logger

from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import (
    SimulationResult,
    simulate,
    switch_state_of,
)
from akkudoktoreos.optimization.objective import Objective, ObjectiveBreakdown
from akkudoktoreos.optimization.search import appliances
from akkudoktoreos.optimization.search.actions import (
    drop_cut_charge,
    import_headroom,
    normalize_discharge,
    release_reserve,
)
from akkudoktoreos.optimization.search.checks import Violation, check_plan, repair_plan
from akkudoktoreos.optimization.search.moves import MoveContext
from akkudoktoreos.optimization.search.settings import SearchSettings, SearchSpace
from akkudoktoreos.optimization.search.warmstart import (
    empty_plan,
    secure_full_charge,
    thermal_rule_heat,
    vehicle_rule_plan,
)

STOP_CONVERGED = "converged"
STOP_MAX_PASSES = "max_passes"
STOP_TIME = "time"

# Every search run gets a number; all TRACE lines of a run carry it.
_RUNS = itertools.count(1)
# Slots whose battery is probed in the final report, largest grid import first.
PROBE_SLOTS = 24


def _kv(fields: dict[str, object]) -> str:
    """Format trace fields as ``key=value`` pairs."""
    return " ".join(f"{key}={value}" for key, value in fields.items())


def _counts(table: dict[str, int]) -> str:
    """Format a count table as ``kind:count`` pairs."""
    return ",".join(f"{key}:{value}" for key, value in sorted(table.items())) or "-"


def _part_values(breakdown: ObjectiveBreakdown) -> dict[str, float]:
    """Return every part of an objective by name [EUR]."""
    return {
        "balance": breakdown.balance_eur,
        "terminal": breakdown.terminal_value_eur,
        "comfort": breakdown.comfort_penalty_eur,
        "protect": breakdown.protection_penalty_eur,
        "heat_end": breakdown.heat_terminal_eur,
        "gas": breakdown.heat_gas_eur,
        "reserve": breakdown.reserve_penalty_eur,
        "import_limit": breakdown.import_limit_penalty_eur,
        "ac_break_even": breakdown.ac_break_even_penalty_eur,
        "vehicle_target": breakdown.vehicle_target_penalty_eur,
        "full_charge": breakdown.full_charge_penalty_eur,
        "vehicle_value": breakdown.vehicle_value_eur,
    }


def _parts(prefix: str, breakdown: ObjectiveBreakdown) -> dict[str, object]:
    """Return the parts of an objective as trace fields with a prefix [EUR].

    Balance and terminal value are always there; a part that is zero is left out.
    """
    return {
        f"{prefix}_{name}": round(value, 6)
        for name, value in _part_values(breakdown).items()
        if name in ("balance", "terminal") or value != 0.0
    }


def _part_deltas(base: ObjectiveBreakdown, trial: ObjectiveBreakdown) -> dict[str, object]:
    """Return the change of every part from base to trial as trace fields [EUR].

    Balance and terminal value are always there; a part that did not change is left out.
    """
    before, after = _part_values(base), _part_values(trial)
    return {
        f"d_{name}": round(after[name] - before[name], 6)
        for name in after
        if name in ("balance", "terminal") or abs(after[name] - before[name]) > 1e-9
    }


def _cell(array: np.ndarray, row: int, slot: int) -> float:
    """Return one value of a device array (devices, slots) or of a slot array (slots,)."""
    values = np.asarray(array)
    return float(values[row, slot]) if values.ndim == 2 else float(values[slot])


@dataclass(frozen=True)
class DeviceRef:
    """A device of the problem.

    Attributes:
        kind: ``"battery"``, ``"vehicle"``, ``"thermal"``, ``"appliance"`` or ``"growatt"``
            (the Growatt switch, index 0).
        index: Index in the respective list of the problem.
    """

    kind: str
    index: int


@dataclass
class SearchStats:
    """What a search did.

    Attributes:
        passes: Passes over the devices, summed over the starts.
        accepted: Accepted moves by kind (``battery``, ``vehicle``, ``thermal``, ``appliance``,
            ``pair_*``).
        rejected: Moves the guard refused, by kind.
        unchanged: Moves that returned the current plan, by kind (``thermal_failed``: the heat
            plan could not be computed, see ``heatplan.plan_heat``; the held plan stays).
        failed_heat_sources: Indices of heat sources with a failed move across all starts.
        pruned: Rejected moves whose first changed slot already looked worse than the current
            plan in the partial simulation, by kind (the exact total was not computed).
        clipped_slots: Slots in which the cut back of a heat plan to the electric power limit
            changed the heat the linear program proposed.
        excess_eur: Sum over the rejected moves that were simulated completely of how far their
            exact objective lay above the held plan [EUR], by kind.
        excess_max_eur: Largest such excess, by kind.
        seconds: Time by phase: ``start``, ``battery``, ``vehicle``, ``thermal``,
            ``appliance``, ``pair``, ``guard``, ``event``, ``total``.
        full_simulations: Simulations of a whole plan.
        partial_simulations: Simulations from the first changed slot on.
        stop: Why the search of the best start ended: ``converged``, ``max_passes`` or ``time``.
        starts: Number of starts (orders of the devices) that were searched.
        winner: ``"warm"`` if the plan comes from the given start plan, ``"cold"`` if it comes
            from a search from scratch (the only value without a start plan).
    """

    passes: int = 0
    accepted: dict[str, int] = field(default_factory=dict)
    rejected: dict[str, int] = field(default_factory=dict)
    unchanged: dict[str, int] = field(default_factory=dict)
    pruned: dict[str, int] = field(default_factory=dict)
    excess_eur: dict[str, float] = field(default_factory=dict)
    excess_max_eur: dict[str, float] = field(default_factory=dict)
    clipped_slots: int = 0
    seconds: dict[str, float] = field(default_factory=dict)
    full_simulations: int = 0
    partial_simulations: int = 0
    stop: str = STOP_CONVERGED
    starts: int = 1
    winner: str = "cold"
    failed_heat_sources: set[int] = field(default_factory=set)


@dataclass(frozen=True, eq=False)
class SearchResult:
    """The outcome of a search.

    Attributes:
        plan: The best plan found.
        objective: Its objective with all parts.
        start_objective: Objective of the start plan (after mapping onto the allowed values).
        stats: Effort and acceptance statistics.
        trace: Objective after the start and after every accepted move (never rising).
        violations: Violations of the allowed values in ``plan`` (empty by construction).
    """

    plan: Plan
    objective: ObjectiveBreakdown
    start_objective: ObjectiveBreakdown
    stats: SearchStats
    trace: list[float]
    violations: list[Violation]


def _first_changed_slot(old: Plan, new: Plan) -> Optional[int]:
    """Return the first slot in which two plans differ, None if they are equal."""
    width = max(
        getattr(old, name).shape[1]
        for name in ("battery_grid_charge", "vehicle_charge", "thermal_heat_w")
        if getattr(old, name).ndim == 2
    )
    changed = np.zeros(width, dtype=bool)
    for name in (
        "battery_grid_charge",
        "battery_discharge_limit",
        "battery_pv_charge",
        "battery_export",
        "vehicle_charge",
        "thermal_heat_w",
        "thermal_gas_w",
    ):
        before, after = getattr(old, name), getattr(new, name)
        if before.size:
            changed |= np.any(before != after, axis=0)
    if old.growatt_switch_state is not None and new.growatt_switch_state is not None:
        changed |= np.asarray(old.growatt_switch_state != new.growatt_switch_state)
    first: Optional[int] = int(np.argmax(changed)) if changed.any() else None
    for row in np.argwhere(old.appliance_starts != new.appliance_starts):
        starts = [
            int(s)
            for s in (old.appliance_starts[tuple(row)], new.appliance_starts[tuple(row)])
            if s >= 0
        ]
        if starts:
            first = min(starts) if first is None else min(first, min(starts))
        elif first is None:
            first = 0
    return first


@dataclass
class _Outcome:
    """The result of the search of one start."""

    plan: Plan
    sim: SimulationResult
    breakdown: ObjectiveBreakdown
    start: ObjectiveBreakdown
    trace: list[float]
    stats: SearchStats


class DeviceSearch:
    """The search of one planning problem."""

    def __init__(
        self,
        problem: PlanningProblem,
        objective: Objective,
        space: Optional[SearchSpace] = None,
        settings: Optional[SearchSettings] = None,
    ):
        """Prepare the search.

        Args:
            problem: The planning task.
            objective: The objective built for the problem.
            space: Appliance start slots; default: anywhere.
            settings: Control levels and effort limits.
        """
        if objective.problem is not problem:
            raise ValueError("The objective belongs to another problem.")
        self.problem = problem
        self.objective = objective
        self.space = space or SearchSpace.default(problem)
        self.settings = settings or SearchSettings()
        if len(self.space.appliances) != len(problem.appliances):
            raise ValueError("The search space needs one schedule per appliance.")
        self._moves = MoveContext(problem, objective, self.settings)
        self._plan: Plan
        self._sim: SimulationResult
        self._breakdown: ObjectiveBreakdown
        self._version = 0
        self._tried: dict[tuple[str, int, int], int] = {}
        self._trace: list[float] = []
        self._stats = SearchStats()
        self._deadline: Optional[float] = None
        self._order_name = "batteries_first"
        self._trace_run = 0

    # ------------------------------------------------------------------ public

    def solve(
        self,
        start: Optional[Plan] = None,
        *,
        affected: Sequence[DeviceRef] = (),
    ) -> SearchResult:
        """Search for a better plan.

        Args:
            start: Start plan; default the empty plan. A plan with values outside the allowed
                set is first mapped onto it. Pass the previous plan moved forward by
                ``shift_plan`` for a rolling planning.
            affected: Devices an event concerns (e.g. a vehicle that leaves earlier): they are
                re-planned first, with their pair moves, before the normal passes run.

        Returns:
            The best plan, its objective, the statistics and the trace.
        """
        clock = time.perf_counter()
        self._trace_run = next(_RUNS)
        settings = self.settings
        deadline = None if settings.time_budget_s is None else clock + settings.time_budget_s
        warm = None if start is None else repair_plan(self.problem, start, self.space, settings)
        # Every start is an independent search (the compiled planners release the interpreter
        # lock), so they run in parallel threads; the result does not depend on the timing.
        # From scratch every order of the devices is a start of its own and the best result
        # counts. A given plan (warm start, event) is one more start next to the full set of
        # cold starts, unless ``warm_start_compare`` is off: then it is the only one.
        orders = settings.start_orders
        starts: list[tuple[Plan, str, Sequence[DeviceRef]]] = []
        if warm is not None:
            if settings.secure_targets:
                warm = secure_full_charge(self.problem, self.objective, warm, self.space, settings)
            starts.append((warm, orders[0], affected))
        cold: list[tuple[Plan, str, Sequence[DeviceRef]]] = []
        if warm is None or settings.warm_start_compare:
            cold_affected = affected if warm is None else ()
            plan = empty_plan(self.problem, self.space, settings)
            if settings.secure_targets:
                plan = secure_full_charge(self.problem, self.objective, plan, self.space, settings)
            cold = [(plan, order, cold_affected) for order in orders]
            if settings.rule_starts:
                rule = vehicle_rule_plan(self.problem, self.objective, self.space, settings)
                if rule is not None and settings.secure_targets:
                    rule = secure_full_charge(
                        self.problem, self.objective, rule, self.space, settings
                    )
                if rule is not None:
                    cold += [(rule, order, cold_affected) for order in orders]
                    for number in range(settings.random_starts):
                        jittered = vehicle_rule_plan(
                            self.problem,
                            self.objective,
                            self.space,
                            settings,
                            noise=settings.random_start_noise,
                            seed=number,
                        )
                        if jittered is not None:
                            cold.append((jittered, orders[number % len(orders)], cold_affected))
        starts += cold
        searches = [self] + [
            DeviceSearch(self.problem, self.objective, self.space, settings) for _ in starts[1:]
        ]
        for search in searches:
            search._trace_run = self._trace_run
        if len(starts) == 1:
            outcomes = [self._search_from(*starts[0], deadline)]
        else:
            with ThreadPoolExecutor(max_workers=len(starts)) as pool:
                futures = [
                    pool.submit(search._search_from, begin, order, ev, deadline)
                    for search, (begin, order, ev) in zip(searches, starts)
                ]
                outcomes = [future.result() for future in futures]
        warm_outcome = outcomes[0] if warm is not None else None
        cold_outcomes = outcomes[1:] if warm is not None else outcomes
        # A candidate whose plan fails the check of the allowed values (the check the planner
        # makes at the end) never wins while another one passes it.
        best, best_valid = self._cheapest_valid(cold_outcomes or outcomes)
        if cold_outcomes and settings.refine_factor > 1:
            # A finer state of charge grid for the best plan: the coarse grid of the starts
            # misses improvements the finer one finds, so the best plan is searched again.
            fine = replace(
                settings,
                dp_transitions=settings.dp_transitions * settings.refine_factor,
                refine_factor=1,
            )
            refiners = [
                DeviceSearch(self.problem, self.objective, self.space, fine) for _ in orders
            ]
            for refiner in refiners:
                refiner._trace_run = self._trace_run
            with ThreadPoolExecutor(max_workers=len(refiners)) as pool:
                futures = [
                    pool.submit(search._search_from, best.plan, order, (), deadline)
                    for search, order in zip(refiners, orders)
                ]
                refined = [future.result() for future in futures]
            outcomes += refined
            best, best_valid = self._cheapest_valid(cold_outcomes + refined)
        winner = "cold"
        if warm_outcome is not None:
            if not cold_outcomes:
                best, winner = warm_outcome, "warm"
            elif not self._passes_check(warm_outcome):
                logger.warning(
                    "The plan of the warm start fails the check of the allowed values and is "
                    "discarded; the plan of the search from scratch is used."
                )
            elif (
                not best_valid
                or warm_outcome.breakdown.total_eur
                <= best.breakdown.total_eur + settings.warm_start_keep_margin_eur
            ):
                # The warm start keeps the plan calm: it wins unless the best cold plan is
                # cheaper by more than the margin (or fails the check).
                best, winner = warm_outcome, "warm"
        stats = SearchStats(stop=best.stats.stop, starts=len(outcomes), winner=winner)
        for outcome in outcomes:
            stats.passes += outcome.stats.passes
            stats.failed_heat_sources.update(outcome.stats.failed_heat_sources)
            stats.clipped_slots += outcome.stats.clipped_slots
            stats.full_simulations += outcome.stats.full_simulations
            stats.partial_simulations += outcome.stats.partial_simulations
            for name in ("accepted", "rejected", "unchanged", "pruned", "excess_eur", "seconds"):
                target = getattr(stats, name)
                for key, value in getattr(outcome.stats, name).items():
                    target[key] = target.get(key, 0) + value
            for key, value in outcome.stats.excess_max_eur.items():
                stats.excess_max_eur[key] = max(stats.excess_max_eur.get(key, 0.0), value)
        # Emit the largest equivalent discharge ceilings for the winning plan, and let the
        # batteries cover unplanned consumption from a reserve they are only held at.
        final = normalize_discharge(self.problem, best.plan, settings, best.sim)
        final = drop_cut_charge(self.problem, final)
        final = release_reserve(self.problem, final, settings)
        if final is not best.plan:
            sim = simulate(self.problem, final)
            best = _Outcome(
                final,
                sim,
                self.objective.evaluate(final, sim),
                best.start,
                best.trace,
                best.stats,
            )
        stats.seconds["total"] = time.perf_counter() - clock
        self._plan, self._sim, self._breakdown = best.plan, best.sim, best.breakdown
        self._trace, self._stats = best.trace, stats
        self._report(best)
        self._log(
            "summary",
            starts=stats.starts,
            winner=winner,
            stop=stats.stop,
            passes=stats.passes,
            accepted=_counts(stats.accepted),
            rejected=_counts(stats.rejected),
            unchanged=_counts(stats.unchanged),
            pruned=_counts(stats.pruned),
            total_eur=round(best.breakdown.total_eur, 6),
            seconds=round(stats.seconds["total"], 3),
        )
        return SearchResult(
            plan=best.plan,
            objective=best.breakdown,
            start_objective=best.start,
            stats=stats,
            trace=list(best.trace),
            violations=check_plan(self.problem, best.plan, self.space, settings),
        )

    def _passes_check(self, outcome: "_Outcome") -> bool:
        """Return whether the plan of an outcome has no violation of the allowed values."""
        return not check_plan(self.problem, outcome.plan, self.space, self.settings)

    def _cheapest_valid(self, candidates: Sequence["_Outcome"]) -> tuple["_Outcome", bool]:
        """Return the cheapest candidate that passes the check, and whether one does.

        If none passes, the cheapest one is returned (the caller reports its violations).
        """
        ordered = sorted(candidates, key=lambda outcome: outcome.breakdown.total_eur)
        for outcome in ordered:
            if self._passes_check(outcome):
                return outcome, True
        return ordered[0], False

    def _search_from(
        self, plan: Plan, order: str, affected: Sequence[DeviceRef], deadline: Optional[float]
    ) -> "_Outcome":
        """Search from ``plan`` with one order of the devices (state of this instance only)."""
        self._stats = SearchStats()
        self._deadline = deadline
        self._order_name = order
        self._tried = {}
        self._trace = []
        self._adopt(plan)
        start = self._breakdown
        self._run(affected)
        if self.problem.thermal and self._out_of_time():
            self._finish_timed_out_heat()
        return _Outcome(
            self._plan, self._sim, self._breakdown, start, list(self._trace), self._stats
        )

    def _finish_timed_out_heat(self) -> None:
        """Offer a bounded heat seed for any source still off when the search ran out of time."""
        problem = self.problem
        limited_import = problem.grid.import_limit_w is not None
        for device, unit in enumerate(problem.thermal):
            thermal = self._sim.thermal
            if thermal is None or self._plan.thermal_heat_w[device].any():
                continue
            available_wh = np.full(problem.slots, np.inf)
            if limited_import:
                available_wh = (
                    np.maximum(import_headroom(problem, self._sim), 0.0)
                    + self._sim.grid_export_wh
                    + self._sim.export_curtailed_wh
                )
            heat = thermal_rule_heat(
                unit,
                thermal.temperature_c[device][1:, 0],
                thermal.electric_wh[device] + available_wh,
            )
            if heat.any():
                candidate = self._plan.copy()
                candidate.thermal_heat_w[device] = heat
                self._consider(candidate, "thermal", preserve_grid_limit=limited_import)

    def _run(self, affected: Sequence[DeviceRef]) -> None:
        """Improve the current plan: the event phase, then passes until nothing improves."""
        if affected:
            event_clock = time.perf_counter()
            self._event_phase(affected)
            self._add_time("event", time.perf_counter() - event_clock)
        self._stats.stop = STOP_MAX_PASSES
        for _ in range(self.settings.max_passes):
            if self._out_of_time():
                self._stats.stop = STOP_TIME
                break
            self._stats.passes += 1
            changed = self._single_pass()
            if not changed:
                changed = self._pair_pass()
            if not changed:
                self._stats.stop = STOP_TIME if self._out_of_time() else STOP_CONVERGED
                break

    # ------------------------------------------------------------------ bookkeeping

    def _add_time(self, phase: str, seconds: float) -> None:
        self._stats.seconds[phase] = self._stats.seconds.get(phase, 0.0) + seconds

    def _count(self, table: dict[str, int], kind: str) -> None:
        table[kind] = table.get(kind, 0) + 1

    def _out_of_time(self) -> bool:
        return self._deadline is not None and time.perf_counter() >= self._deadline

    def _adopt(self, plan: Plan) -> None:
        """Make ``plan`` the current plan (full simulation and objective)."""
        self._plan = plan
        self._sim = simulate(self.problem, plan)
        self._stats.full_simulations += 1
        self._breakdown = self.objective.evaluate(plan, self._sim)
        self._version += 1
        self._trace.append(self._breakdown.total_eur)

    def _partial_total(self, plan: Plan, slot: int) -> float:
        """Return the objective of ``plan`` from ``slot`` on, starting from the current state."""
        thermal = None if self._sim.thermal is None else self._sim.thermal.state_at(slot)
        result = simulate(self.problem, plan, slot, self._sim.soc_wh[:, slot], thermal)
        self._stats.partial_simulations += 1
        earlier = self._sim.soc_pct[:, :slot]
        return self.objective.evaluate(plan, result, earlier).total_eur

    def _consider(self, candidate: Plan, kind: str, *, preserve_grid_limit: bool = False) -> bool:
        """The guard: take the candidate if the exact objective falls; return whether it was taken.

        Every move of every device, the heat plan of the linear program included, goes through
        here and is taken only if the exact objective of the whole plan falls by more than
        ``min_improvement_eur``. The objective of the accepted plans is therefore strictly
        decreasing and bounded below (the exact objective of any plan is finite and the plans
        are bounded), so the sequence of plans converges and cannot return to an earlier plan:
        a two-cycle between the heat plan and the electric plans is impossible. No holding price
        or round limit is needed for that; the time budget only stops the search early.
        A timed-out heat seed also has to keep the current import excess from growing in any slot.
        Every decision is logged as a ``TRACE guard`` line, whatever the kind of the move.
        """
        clock = time.perf_counter()
        eps = self.settings.min_improvement_eur
        current = self._breakdown
        first = _first_changed_slot(self._plan, candidate)
        accepted = False
        outcome = "unchanged"
        breakdown: Optional[ObjectiveBreakdown] = None
        if first is None:
            self._count(self._stats.unchanged, kind)
        else:
            outcome = "pruned"
            promising = True
            if first > 0:
                promising = (
                    self._partial_total(candidate, first)
                    < self._partial_total(self._plan, first) - eps
                )
            if promising:
                result = simulate(self.problem, candidate)
                self._stats.full_simulations += 1
                outcome = "import_limit"
                if not preserve_grid_limit or not np.any(
                    result.import_excess_wh > self._sim.import_excess_wh + 1e-6
                ):
                    breakdown = self.objective.evaluate(candidate, result)
                    if breakdown.total_eur < current.total_eur - eps:
                        outcome = "accepted"
                        self._plan, self._sim, self._breakdown = candidate, result, breakdown
                        self._version += 1
                        self._trace.append(breakdown.total_eur)
                        accepted = True
                    else:
                        outcome = "not_better"
                        excess = breakdown.total_eur - current.total_eur
                        self._stats.excess_eur[kind] = (
                            self._stats.excess_eur.get(kind, 0.0) + excess
                        )
                        self._stats.excess_max_eur[kind] = max(
                            self._stats.excess_max_eur.get(kind, excess), excess
                        )
            else:
                self._count(self._stats.pruned, kind)
            self._count(self._stats.accepted if accepted else self._stats.rejected, kind)
        self._guard_log(kind, outcome, first, breakdown, current)
        self._add_time("guard", time.perf_counter() - clock)
        return accepted

    def _guard_log(
        self,
        kind: str,
        outcome: str,
        first: Optional[int],
        breakdown: Optional[ObjectiveBreakdown],
        current: ObjectiveBreakdown,
    ) -> None:
        """Log the decision of the guard for one candidate: one line, whatever the kind."""
        fields: dict[str, object] = {
            "kind": kind,
            "order": self._order_name,
            "outcome": outcome,
            "first_slot": "-" if first is None else first,
            "cur_eur": round(current.total_eur, 6),
        }
        if breakdown is not None:
            fields["cand_eur"] = round(breakdown.total_eur, 6)
            fields["delta_eur"] = round(breakdown.total_eur - current.total_eur, 6)
            fields.update(_parts("cand", breakdown))
            fields.update(_parts("cur", current))
        self._log("guard", **fields)

    def _log(self, event: str, **fields: object) -> None:
        """Log one decision of the search as ``TRACE <event> run=<n> key=value ...``."""
        logger.info("TRACE {} run={} {}", event, self._trace_run, _kv(fields))

    def _move_log(self, kind: str, index: str, outcome: str) -> None:
        """Log a move that gave no candidate, so that no move disappears silently."""
        self._log("move", kind=kind, index=index, order=self._order_name, outcome=outcome)

    def _report(self, best: "_Outcome") -> None:
        """Log the decisions behind the final plan: one line per slot and the battery probes.

        Logging only: the plan does not change, and an error here is logged and does not stop the
        planning.
        """
        try:
            self._report_slots(best)
        except Exception as exc:
            logger.warning("TRACE report failed: {}: {}", type(exc).__name__, exc)

    def _report_slots(self, best: "_Outcome") -> None:
        """Log every slot of the final plan, then probe the slots where the battery idles."""
        problem = self.problem
        plan, sim = best.plan, best.sim
        thermal = sim.thermal
        batteries = len(problem.batteries)
        heaters = len(problem.thermal)
        levels = self.settings.discharge_levels_of(0) if batteries else ()
        ceiling = float(levels[-1]) if levels else 1.0
        idle_slots: list[int] = []
        for slot in range(problem.slots):
            fields: dict[str, object] = {
                "t": slot,
                "price_eur_kwh": round(float(problem.import_price_per_wh[slot]) * 1000.0, 4),
                "pv_wh": round(float(problem.pv_wh[slot]), 1),
                "load_wh": round(float(sim.load_wh[slot]), 1),
                "import_wh": round(float(sim.grid_import_wh[slot]), 1),
                "export_wh": round(float(sim.grid_export_wh[slot]), 1),
            }
            idle = False
            for battery in range(batteries):
                unit = problem.batteries[battery]
                low = unit.min_soc_pct / 100.0 * unit.capacity_wh
                soc = _cell(sim.soc_wh, battery, slot)
                discharge = _cell(sim.battery_discharge_ac_wh, battery, slot)
                fields[f"bat{battery}_soc_wh"] = round(soc, 1)
                fields[f"bat{battery}_min_wh"] = round(low, 1)
                fields[f"bat{battery}_ceiling"] = round(
                    float(plan.battery_discharge_limit[battery, slot]), 4
                )
                fields[f"bat{battery}_discharge_wh"] = round(discharge, 1)
                fields[f"bat{battery}_grid_charge_wh"] = round(
                    _cell(sim.battery_grid_charge_ac_wh, battery, slot), 1
                )
                if battery == 0:
                    idle = bool(
                        sim.grid_import_wh[slot] > 1.0 and discharge < 1.0 and soc > low + 1.0
                    )
            for device in range(heaters):
                if thermal is not None:
                    fields[f"heat{device}_el_wh"] = round(
                        _cell(thermal.electric_wh, device, slot), 1
                    )
                    fields[f"heat{device}_w"] = round(_cell(thermal.heat_w, device, slot), 1)
                    fields[f"heat{device}_room_c"] = round(
                        float(thermal.temperature_c[device][slot, 0]), 2
                    )
                if np.size(plan.thermal_gas_w):
                    fields[f"heat{device}_gas_w"] = round(
                        _cell(plan.thermal_gas_w, device, slot), 1
                    )
            fields["idle"] = int(idle)
            if idle:
                idle_slots.append(slot)
            self._log("slot", **fields)
        self._log(
            "probes",
            idle_slots=len(idle_slots),
            probed=min(len(idle_slots), PROBE_SLOTS),
            ceiling=round(ceiling, 4),
        )
        largest = sorted(idle_slots, key=lambda slot: -float(sim.grid_import_wh[slot]))
        for slot in largest[:PROBE_SLOTS]:
            self._probe(best, slot, ceiling)
        self._log(
            "end",
            final_soc_wh=[round(float(value), 1) for value in sim.final_soc_wh],
            terminal_eur=round(best.breakdown.terminal_value_eur, 6),
            balance_eur=round(best.breakdown.balance_eur, 6),
            total_eur=round(best.breakdown.total_eur, 6),
        )

    def _probe(self, best: "_Outcome", slot: int, ceiling: float) -> None:
        """Log what one slot of battery discharge (ceiling of the battery) changes in the objective.

        The plan of the search does not change; the probe works on a copy.
        """
        problem = self.problem
        trial = best.plan.copy()
        trial.battery_discharge_limit[0, slot] = ceiling
        breakdown = self.objective.evaluate(trial, simulate(problem, trial))
        base = best.breakdown
        later = problem.import_price_per_wh[slot + 1 :]
        unit = problem.batteries[0]
        self._log(
            "probe",
            slot=slot,
            price_eur_kwh=round(float(problem.import_price_per_wh[slot]) * 1000.0, 4),
            later_max_eur_kwh=round(float(later.max()) * 1000.0, 4) if later.size else "-",
            later_min_eur_kwh=round(float(later.min()) * 1000.0, 4) if later.size else "-",
            import_wh=round(float(best.sim.grid_import_wh[slot]), 1),
            soc_wh=round(_cell(best.sim.soc_wh, 0, slot), 1),
            min_wh=round(unit.min_soc_pct / 100.0 * unit.capacity_wh, 1),
            ceiling=round(ceiling, 4),
            delta_eur=round(breakdown.total_eur - base.total_eur, 6),
            **_part_deltas(base, breakdown),
        )

    # ------------------------------------------------------------------ moves

    def _storage_of(self, ref: DeviceRef) -> int:
        """Return the storage index of a battery or vehicle."""
        return ref.index if ref.kind == "battery" else len(self.problem.batteries) + ref.index

    def _device_move(self, ref: DeviceRef) -> bool:
        """Re-plan one device; return whether the plan changed."""
        key = (ref.kind, ref.index, -1)
        if self._tried.get(key) == self._version:
            return False
        clock = time.perf_counter()
        before = self._version
        if ref.kind == "appliance":
            self._appliance_move(ref.index)
        elif ref.kind == "growatt":
            self._switch_move()
        elif ref.kind == "thermal":
            remaining = (
                None if self._deadline is None else max(self._deadline - time.perf_counter(), 0.0)
            )
            self._moves.clipped_slots = 0
            candidate = self._moves.plan_thermal(
                self._plan, self._sim, ref.index, time_limit_s=remaining
            )
            self._stats.clipped_slots += self._moves.clipped_slots
            self._add_time("thermal", time.perf_counter() - clock)
            if candidate is not None:
                # A rejected heat plan leaves the plan held: the heat plan stays as it was.
                self._consider(candidate, "thermal")
            else:
                self._move_log("thermal", str(ref.index), "no_candidate")
                if self.problem.thermal[ref.index].heat_limit_w.any():
                    self._count(self._stats.unchanged, "thermal_failed")
                    self._stats.failed_heat_sources.add(ref.index)
        else:
            candidate = self._moves.plan_single(self._plan, self._sim, self._storage_of(ref))
            self._add_time(ref.kind, time.perf_counter() - clock)
            if candidate is not None:
                self._consider(candidate, ref.kind)
            else:
                self._move_log(ref.kind, str(ref.index), "no_candidate")
            if (
                ref.kind == "vehicle"
                and self.settings.vehicle_frozen_view
                and self.problem.batteries
            ):
                self._vehicle_frozen_move(ref)
        if ref.kind == "appliance":
            self._add_time("appliance", time.perf_counter() - clock)
        changed = self._version != before
        if not changed:
            self._tried[key] = self._version
        return changed

    def _vehicle_frozen_move(self, ref: DeviceRef) -> None:
        """Re-plan a vehicle as if the batteries did not discharge, and offer the result to the guard.

        Planned against a battery that discharges into it, charging looks nearly free (the later
        loss of that energy is not followed), and the plan spreads thinly over the night. Seen
        without the discharge the vehicle takes the cheap hours and the PV surplus; the guard
        decides with the exact objective, the batteries then follow in their own move.
        """
        clock = time.perf_counter()
        frozen = self._plan.copy()
        frozen.battery_discharge_limit[:] = 0.0
        frozen_sim = simulate(self.problem, frozen)
        self._stats.full_simulations += 1
        candidate = self._moves.plan_single(frozen, frozen_sim, self._storage_of(ref))
        self._add_time("vehicle", time.perf_counter() - clock)
        if candidate is None:
            self._move_log("vehicle_frozen", str(ref.index), "no_candidate")
            return
        merged = self._plan.copy()
        merged.vehicle_charge[ref.index] = candidate.vehicle_charge[ref.index]
        self._consider(merged, "vehicle_frozen")

    def _appliance_move(self, index: int) -> None:
        schedule = self.space.appliances[index]
        cycles = self.problem.appliance_cycles[index]
        current = self._plan.appliance_starts[index, :cycles]
        if appliances.joint_size(schedule, cycles) <= self.settings.appliance_joint_limit:
            self._try_rows(index, appliances.joint_rows(schedule, cycles))
            return
        for _ in range(2):
            moved = False
            for cycle in range(cycles):
                current = self._plan.appliance_starts[index, :cycles]
                rows = appliances.cycle_rows(schedule, current, cycle)
                moved |= self._try_rows(index, rows)
            if not moved:
                break

    def _try_rows(self, index: int, rows: list[np.ndarray]) -> bool:
        """Evaluate start rows of an appliance as a batch and take the best one if it is better."""
        if not rows:
            return False
        cycles = self.problem.appliance_cycles[index]
        plans = [self._plan]
        for row in rows:
            candidate = Plan(
                battery_grid_charge=self._plan.battery_grid_charge,
                battery_discharge_limit=self._plan.battery_discharge_limit,
                battery_pv_charge=self._plan.battery_pv_charge,
                battery_export=self._plan.battery_export,
                vehicle_charge=self._plan.vehicle_charge,
                appliance_starts=self._plan.appliance_starts.copy(),
                thermal_heat_w=self._plan.thermal_heat_w,
            )
            candidate.appliance_starts[index, :cycles] = row
            plans.append(candidate)
        guard_clock = time.perf_counter()
        totals = self.objective.evaluate_batch(plans).total_eur
        self._stats.full_simulations += len(plans)
        best = int(np.argmin(totals[1:])) + 1
        accepted = bool(totals[best] < totals[0] - self.settings.min_improvement_eur)
        if accepted:
            self._adopt(plans[best])
        self._count(self._stats.accepted if accepted else self._stats.rejected, "appliance")
        self._add_time("guard", time.perf_counter() - guard_clock)
        return accepted

    def _pair_move(self, kind: str, first: DeviceRef, second: DeviceRef) -> bool:
        """Re-plan two storages together, repeating while it pays (the corridor follows the plan)."""
        key = (kind, self._storage_of(first), self._storage_of(second))
        if self._tried.get(key) == self._version:
            return False
        changed = False
        for _ in range(3):
            if self._out_of_time():
                break
            clock = time.perf_counter()
            candidate = self._moves.plan_pair(
                self._plan, self._sim, self._storage_of(first), self._storage_of(second)
            )
            self._add_time("pair", time.perf_counter() - clock)
            if candidate is None:
                self._move_log(f"pair_{kind}", f"{first.index}_{second.index}", "no_candidate")
                break
            if not self._consider(candidate, f"pair_{kind}"):
                break
            changed = True
        if not changed:
            self._tried[key] = self._version
        return changed

    # ------------------------------------------------------------------ passes

    def _order(self) -> list[DeviceRef]:
        """Return the devices in the order of this start; appliances always come last.

        ``batteries_first``: batteries by size, then vehicles by departure.
        ``vehicles_first``: the other way round. Neither is better on every case (sum over the
        8 scenarios: plant A 3.36 against 5.54 EUR, plant B 85.0 against 82.2 EUR), so from
        scratch both are searched.
        """
        problem = self.problem
        batteries = len(problem.batteries)
        available = np.asarray(problem.kernel_arrays()["storage_available"])

        def departure(vehicle: int) -> int:
            plugged = np.nonzero(available[batteries + vehicle] > 0.0)[0]
            return int(plugged[-1]) if plugged.size else -1

        vehicles = [
            DeviceRef("vehicle", v)
            for v in sorted(range(len(problem.vehicles)), key=lambda v: (departure(v), v))
        ]
        sizes = [
            DeviceRef("battery", b)
            for b in sorted(range(batteries), key=lambda b: (-problem.batteries[b].capacity_wh, b))
        ]
        first, second = (
            (sizes, vehicles) if self._order_name == "batteries_first" else (vehicles, sizes)
        )
        heat = [DeviceRef("thermal", t) for t in range(len(problem.thermal))]
        position = self.settings.thermal_order
        head = heat if position in ("first", "firstlast") else []
        tail = heat if position in ("last", "firstlast") else []
        switch = [DeviceRef("growatt", 0)] if problem.growatt_switch_enabled else []
        appliances = [DeviceRef("appliance", a) for a in range(len(problem.appliances))]
        return head + first + second + tail + switch + appliances

    def _switch_move(self) -> None:
        """Flip the Growatt switch slot by slot where the exact objective falls.

        Only slots in which the Growatt planes produce are tried, so the switch stays on self
        use at night. Each flip goes through the guard: it is kept only if the whole plan
        gets cheaper. The plan carries its switch state from here on.
        """
        problem = self.problem
        if self._plan.growatt_switch_state is None:
            # Make the current state explicit so that changed slots can be detected. Without a
            # fixed state of the problem every slot starts on self use (0).
            start = switch_state_of(problem, self._plan)
            if start is None:
                start = np.zeros(problem.slots)
            self._plan = replace(self._plan, growatt_switch_state=np.array(start, dtype=float))
        for slot in np.nonzero(problem.pv_growatt_wh > 0.0)[0]:
            if self._out_of_time():
                break
            state = np.array(self._plan.growatt_switch_state, dtype=float)
            state[slot] = 1.0 - state[slot]
            candidate = self._plan.copy()
            candidate.growatt_switch_state = state
            self._consider(candidate, "growatt")

    def _single_pass(self) -> bool:
        changed = False
        for ref in self._order():
            if self._out_of_time():
                break
            changed |= self._device_move(ref)
        return changed

    def _pairs(self, kinds: tuple[str, ...]) -> list[tuple[str, DeviceRef, DeviceRef]]:
        problem = self.problem
        vehicles = [DeviceRef("vehicle", v) for v in range(len(problem.vehicles))]
        batteries = [DeviceRef("battery", b) for b in range(len(problem.batteries))]
        batteries.sort(key=lambda r: (-problem.batteries[r.index].capacity_wh, r.index))
        pairs: list[tuple[str, DeviceRef, DeviceRef]] = []
        if "ee" in kinds:
            pairs += [("ee", a, b) for a, b in itertools.combinations(vehicles, 2)]
        if "eb" in kinds:
            pairs += [("eb", v, b) for v in vehicles for b in batteries]
        if "bb" in kinds:
            pairs += [("bb", a, b) for a, b in itertools.combinations(batteries, 2)]
        return pairs

    def _pair_pass(self, only: Optional[set[DeviceRef]] = None) -> bool:
        changed = False
        for kind, first, second in self._pairs(self.settings.pair_moves):
            if only is not None and first not in only and second not in only:
                continue
            if self._out_of_time():
                break
            changed |= self._pair_move(kind, first, second)
        return changed

    def _event_phase(self, affected: Sequence[DeviceRef]) -> None:
        """Re-plan the devices an event concerns first, then their pair moves."""
        for ref in affected:
            if self._out_of_time():
                return
            self._device_move(ref)
        self._pair_pass(only=set(affected))
