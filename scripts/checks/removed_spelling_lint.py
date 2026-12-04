"""Repo-wide tripwire: no removed spelling creeps back in as a taught spelling.

The 2026-08 shim-removal pass (RULINGS Batch-8: FULL deletion, clean v2)
deleted every runtime deprecation shim, warned alias, alias property, and
moved-name redirect. ``scripts/checks/deprecation_inventory.py`` pins the PACKAGE
deprecation-free (AST scanners over shipped code); THIS module pins the REPO
free of the deleted spellings themselves -- code, docs, notebooks, examples,
benchmarks, scripts -- so a stale example or a resurrected alias cannot creep
back after the sweep (the S02 review found 20 such residues; its closure
greps are the method this lint freezes).

Scope boundary (mirrors the removal ruling):

- Torch-version compatibility (``HAS_*`` flags) and artifact-format
  compatibility (tlspec floors, the one refusal of files saved by 2.x) are
  NOT shims and are not matched.
- Method-level ``vis_*`` implementation params on ``draw``/``draw_backward``/
  ``draw_combined`` (``vis_mode``, ``vis_outpath``, ``vis_node_mode``,
  ``vis_buffers``, ...) are the KEPT non-warning spellings owned by the
  naming session -- deliberately absent from the forbidden set.
- The allowlist below is a LEDGER: every entry names an audited legitimate
  reference (history record, removal-record prose, a ``pytest.raises``
  absence pin, or the deprecation scanners themselves). An entry whose file
  no longer matches goes STALE and fails the lint until the row is pruned.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from _harness import REPO_ROOT, run_checks

_REPO_ROOT = REPO_ROOT

_SCAN_SUFFIXES = (".py", ".md", ".ipynb", ".rst", ".txt", ".yml", ".yaml")

#: Forbidden-spelling groups. Every pattern targets a spelling the shim
#: removal DELETED, written to miss the surviving canonical spellings
#: (``torchlens.validation.validate_forward_pass`` does not match the
#: ``tl_moved`` row for ``validate_forward_pass`` because the qualifier
#: requires ``tl.``/``torchlens.`` immediately before the name).
_FORBIDDEN: dict[str, re.Pattern[str]] = {
    # The deleted deprecation machinery itself.
    "machinery": re.compile(r"\bwarn_deprecated_alias\b|\bTorchLensDeprecationWarning\b"),
    # Paper-era 1.x API names (fully removed; no canonical home keeps them).
    "paper_era": re.compile(
        r"\b(?:log_forward_pass|validate_model_activations|validate_saved_activations"
        r"|draw_model_graph|render_model_graph|ModelHistory|get_model_structure"
        r"|show_model_structure)\b"
    ),
    # Removed top-level spellings: the name is only illegal QUALIFIED at the
    # root (its canonical home is a submodule, or it was renamed outright).
    "tl_moved": re.compile(
        r"\b(?:tl|torchlens)\.(?:peek|batched_extract|record_span|intervening|replay"
        r"|replay_from|rerun|summary|show_model_graph|draw_backward|draw_combined"
        r"|validate_forward_pass|validate_backward_pass|validate_saved_outs"
        r"|load_intervention_spec|StreamingOptions|VisualizationOptions|wrap_torch"
        r"|unwrap_torch|wrapped|get_model_metadata|check_spec_compat"
        r"|check_metadata_invariants|resolve_sites|preview_fastlog"
        r"|ModuleInputSnapshot|PreHookEffect|TensorInputObservation|TraceState"
        r"|SaveLevel|zero_grad|scale_grad|clamp_grad|add_grad_noise|clip_grad|hook_grad)\b"
    ),
    # Removed Trace/Op/Layer/Bundle method spellings (canonical: do/run/
    # span/conditional_arm_entry_edges; push, push_from and attach_hooks
    # folded into do). ``validate_saved_outs`` is absent on
    # purpose: the INTERNAL ``validation._core.validate_saved_outs`` keeps the
    # name (its zero-reference ``validate_trace_saved_outs`` rename re-export
    # was deleted by the F38 punch list); only the top-level spelling was
    # removed, and the ``tl_moved`` row covers it.
    # ``(?<!_trace_hooks)`` keeps the private moved body
    # ``_trace_hooks.attach_hooks(...)`` out of reach, as the ``attach_hooks`` group does.
    "methods": re.compile(
        r"(?<!_trace_hooks)\.(?:replay|replay_from|rerun|record_span|push|push_from|attach_hooks"
        r"|conditional_then_entry_edges|conditional_elif_entry_edges"
        r"|conditional_else_entry_edges"
        r"|resolve_sites|by_operator|by_module|by_module_and_operator)\s*\("
    ),
    # Flat capture/save kwargs on a single-line trace() call. Grouped-option
    # reuse of the same field names is legal, so a line that spells a grouped
    # bundle (``...Options(``, ``options.``) is exempt; multi-line calls are
    # out of reach for a line lint and are covered by the runtime TypeError.
    "trace_flat": re.compile(
        r"(?:tl|torchlens)\.trace\s*\([^)\n]*\b(?:layers_to_save|vis_mode|vis_opt"
        r"|replayable|backward_ready|output_style|output_head|random_seed"
        r"|save_grads|structure_only|save_outs_to|out_sink|keep_outs_in_memory"
        r"|activation_transform|save_arg_values|capture_container_structure)\s*="
    ),
    # Removed capture options spelled as CaptureOptions fields on one line. The
    # grouped-bundle exemption of ``trace_flat`` assumes the field survives in
    # the bundle; these four left ``CaptureOptions`` with their flat spellings
    # (the ``trace_forward_kwargs_unrouted`` row names each replacement).
    "options_flat": re.compile(
        r"\bCaptureOptions\s*\([^)\n]*\b(?:layers_to_save|output_style|output_head"
        r"|save_preview)\s*="
    ),
    # Removed record()/dry_run()/Recorder() predicate aliases.
    "keep_op": re.compile(r"\b(?:record|dry_run|Recorder)\s*\([^)\n]*\bkeep_(?:op|module)\s*="),
    # Crawler-era no-op wrap kwargs and stub functions.
    "patch": re.compile(
        r"\bpatch_detached_references\b"
        r"|wrap_torch\s*\([^)\n]*\b(?:patch_policy|patch_modules)\s*="
    ),
    # Inert backward-perturbation flag.
    "perturb": re.compile(r"\bperturb_saved_grads\b"),
    # Removed draw()/show() warned alias (vis_mode is the kept method param).
    "vis_opt": re.compile(r"\bvis_opt\s*="),
    # Removed premade-view spellings (JMT 4 Nov 2026 lens lock, no alias): the
    # interventions highlight is ``trace.draw(view="interventions")`` and the
    # blueprint view was dropped (plain ``trace.draw()`` is the full picture).
    "draw_highlight": re.compile(
        r"\.draw\s*\([^)\n]*\bhighlight\s*=|\bDrawHighlightLiteral\b"
        r"|\bview\s*=\s*['\"]blueprint['\"]"
    ),
    # Removed legacy bool VALUES for buffer visibility (tri-state only).
    "buffers_bool": re.compile(r"\bshow_buffers\s*=\s*(?:True|False)\b"),
    # Removed 'vision'/'attention' node-style presets (canonical:
    # node_spec_fn=torchlens.experimental.node_styles.<style>_node_mode).
    "node_style_domain": re.compile(r"\bnode_(?:style|mode)\s*=\s*['\"](?:vision|attention)['\"]"),
    # Removed inert/alias option-constructor kwargs.
    "inert_opts": re.compile(
        r"SaveOptions\s*\([^)\n]*\b(?:output_dir|save_level|bundle_format)\s*="
        r"|ReplayOptions\s*\([^)\n]*\b(?:is_appended|device_override)\s*="
        r"|InterventionOptions\s*\([^)\n]*\b(?:helper_validation|auto_promote"
        r"|cohort_migration|error_severity_threshold)\s*="
        r"|StreamingOptions\s*\([^)\n]*\b(?:save_outs_to|keep_outs_in_memory|out_sink)\s*="
        r"|VisualizationOptions\s*\([^)\n]*\b(?:mode|max_module_depth|layout_engine"
        r"|node_mode)\s*="
    ),
    # Batch-2 removals (remove-and-rename, no shim): the profiler bridge's
    # execution_trace (U53.1; join stays) and explain's JSON form
    # (defaults.7; the machine projection is trace.to_agent_json()).
    "batch2_report": re.compile(
        r"\bprofiler\.execution_trace\b|\bexecution_trace\s*\("
        r"|\bexplain\s*\([^)\n]*\bformat\s*="
    ),
    # Round-1 rename removals the examples/notebooks audit found still taught
    # (remove-and-rename, no shim): the quantity classes left the root for
    # ``torchlens.types``; ``Trace.grad_fns`` is ``trace.autograd.grad_fns``
    # (``Bundle.grad_fns`` is live, so only receivers named like a trace or
    # log match); ``AttributionError`` is exported from ``tl.errors`` only
    # (``attr`` is the audit notebooks' alias for ``tl.attribution``); and
    # ``ReadTable.for_target`` is ``ReadTable.target``.
    "r1_renames": re.compile(
        r"(?<![\w.])(?:tl|torchlens)\.(?:Bytes|Duration|Flops|Macs|Quantity)\b"
        r"|\bfrom\s+torchlens\s+import\s+(?:\([^)]*?|[^\n]*?)"
        r"\b(?:Bytes|Duration|Flops|Macs|Quantity)\b"
        r"|\b\w*(?:trace|log)\w*\.grad_fns\b"
        r"|(?<![\w.])(?:(?:tl|torchlens)\.)?(?:attribution|attr)\.AttributionError\b"
        r"|\bfor_target\b"
    ),
    # The runnable package move (remove-and-rename, no shim): the root runnable
    # modules live in the private ``torchlens._runnable`` package as bare
    # submodules (``torchlens._runnable.state``); the dotted and path spellings
    # of the old root modules name nothing. ``torchlens._runnable`` itself is
    # unchanged, so the pattern needs the underscore after the package name.
    "runnable_package": re.compile(r"\btorchlens[./]_runnable_[a-z]"),
    # Root doors docs kept teaching after they left (remove-and-rename, no
    # shim): ``tl.save(trace, path)`` is ``trace.save(path)``; ``swap_with``
    # lives at ``torchlens.intervention._helpers.swap_with`` (the interventions
    # rename took it off the root); ``CaptureOptions(intervention_ready=...)``
    # is ``replayable=``.
    "root_doors": re.compile(
        r"(?<![\w.])(?:tl|torchlens)\.save\("
        r"|(?<![\w.])(?:tl|torchlens)\.swap_with\b"
        r"|\bintervention_ready\s*="
    ),
    # The hook-staging door folded into ``do`` (3.0 surface review, no shim):
    # ``trace.attach_hooks(site, hook)`` is ``trace.do(site, hook, model=model,
    # inputs=x)``; a remedy that says "attach_hooks() again" teaches a door that
    # is gone. The receiver list keeps the private ``_trace_hooks.attach_hooks``
    # body (the moved method) and the ``"attach_hooks"`` state_history kind
    # (a live record value) out of reach; ``_attach_hooks`` never matches.
    "attach_hooks": re.compile(
        r"(?<![\w.])(?:trace|log|fork|layer|op|member|bundle|self|Trace|Layer|Op|Bundle)"
        r"\.attach_hooks\b"
        r"|(?<![\w.])(?<!def )attach_hooks\("
    ),
}

#: Lines spelling a grouped-option bundle are exempt from ``trace_flat``.
_GROUPED_OPTION_LINE = re.compile(r"Options\s*\(|options\.")

_TL_MOVED_NEEDLE_NAMES = (
    "peek",
    "batched_extract",
    "record_span",
    "intervening",
    "replay",  # prefix also covers replay_from
    "rerun",
    # "summary" left this needle list 2026-08-26 (workstream A07, summary
    # memo A8): tl.summary is UN-removed as the first-class one-call front
    # door, so the spelling is canonical again.
    "show_model_graph",
    "draw_backward",
    "draw_combined",
    "validate_forward_pass",
    "validate_backward_pass",
    "validate_saved_outs",
    "load_intervention_spec",
    "StreamingOptions",
    "VisualizationOptions",
    "wrap_torch",
    "unwrap_torch",
    "wrapped",
    "get_model_metadata",
    "check_spec_compat",
    "check_metadata_invariants",
    "resolve_sites",
    "preview_fastlog",
    "ModuleInputSnapshot",
    "PreHookEffect",
    "TensorInputObservation",
    "TraceState",
    "SaveLevel",
    # Gradient-only edit helpers, removed for edits on tl.grad(site) (gradient sites).
    "zero_grad",
    "scale_grad",
    "clamp_grad",
    "add_grad_noise",
    "clip_grad",
    "hook_grad",
)

#: Plain-substring prefilter needles per group: a group's regex can only
#: match text containing at least one of its needles (C-level ``in`` scans
#: keep the lint inside its runtime budget; the red-capability test
#: routes through this same filter, so needle/regex drift fails loudly).
_NEEDLES: dict[str, tuple[str, ...]] = {
    "machinery": ("warn_deprecated_alias", "TorchLensDeprecationWarning"),
    "paper_era": (
        "log_forward_pass",
        "validate_model_activations",
        "validate_saved_activations",
        "draw_model_graph",
        "render_model_graph",
        "ModelHistory",
        "get_model_structure",
        "show_model_structure",
    ),
    "tl_moved": tuple(
        f"{qualifier}.{name}"
        for qualifier in ("tl", "torchlens")
        for name in _TL_MOVED_NEEDLE_NAMES
    ),
    "methods": (
        ".replay",
        ".rerun",
        ".record_span",
        ".push",  # prefix also covers push_from
        ".attach_hooks",
        ".conditional_then_entry_edges",
        ".conditional_elif_entry_edges",
        ".conditional_else_entry_edges",
        ".resolve_sites",
        ".by_operator",
        ".by_module",
    ),
    "trace_flat": ("tl.trace", "torchlens.trace"),
    "options_flat": ("CaptureOptions",),
    "keep_op": ("keep_op", "keep_module"),
    "patch": ("patch_detached_references", "patch_policy", "patch_modules"),
    "perturb": ("perturb_saved_grads",),
    "vis_opt": ("vis_opt",),
    "draw_highlight": ("highlight", "Highlight", "blueprint"),
    "buffers_bool": ("show_buffers",),
    "node_style_domain": ("node_style", "node_mode"),
    "inert_opts": (
        "SaveOptions",
        "ReplayOptions",
        "InterventionOptions",
        "StreamingOptions",
        "VisualizationOptions",
    ),
    "batch2_report": ("execution_trace", "explain"),
    "r1_renames": (
        "Bytes",
        "Duration",
        "Flops",
        "Macs",
        "Quantity",
        "grad_fns",
        "AttributionError",
        "for_target",
    ),
    "runnable_package": ("torchlens._runnable_", "torchlens/_runnable_"),
    "root_doors": ("tl.save", "torchlens.save", "swap_with", "intervention_ready"),
    "attach_hooks": ("attach_hooks",),
}

#: The audited-legitimate ledger: path -> (groups | {"ALL"}, reason).
#: Every row must still MATCH (a stale row fails the lint until pruned).
_ALLOWED: dict[str, tuple[frozenset[str], str]] = {
    "tests/test_report_explain.py": (
        frozenset({"batch2_report"}),
        "pytest.raises absence pin: explain(format=...) is removed (defaults.7)",
    ),
    "CHANGELOG.md": (
        frozenset({"ALL"}),
        "release history; records the old spellings as history by design",
    ),
    "benchmarks/intervention_overhead_results.md": (
        frozenset({"ALL"}),
        "generated results record with an explicit history note (S02-fix C3b)",
    ),
    "docs/reference/deprecations.md": (
        frozenset({"ALL"}),
        "THE removed-spellings ledger; naming old spellings is its job",
    ),
    "MIGRATIONS.md": (
        frozenset({"attach_hooks"}),
        "removal record: the 3.0 member moves name the removed hook doors",
    ),
    "tests/test_members_fold_rulings.py": (
        frozenset({"attach_hooks"}),
        "pytest.raises redirect pin: Trace.attach_hooks refuses typed and names do",
    ),
    "docs/migration/v2.0_api_changes.md": (
        frozenset({"ALL"}),
        "migration ledger; maps old spellings to canonical ones",
    ),
    "tools/codemods/r2_ambiguous.py": (
        frozenset({"root_doors"}),
        "codemod decision keys quote contract lines verbatim as they stood at the rename",
    ),
    "tests/test_swap_with_string_cert10.py": (
        frozenset({"root_doors"}),
        "history docstring: records that tl.swap_with(<string>) was once documented",
    ),
    "docs/migration/scoped_detached_patching.md": (
        frozenset({"patch", "tl_moved"}),
        "removal-record prose for the crawler-era patch surface",
    ),
    "docs/backward.md": (
        frozenset({"tl_moved"}),
        "removal-record prose: names the former tl.intervening alias as removed",
    ),
    "docs/performance.md": (
        frozenset({"tl_moved"}),
        "removal-record prose: names the former tl.batched_extract alias as removed",
    ),
    "docs/used_by.md": (
        frozenset({"paper_era"}),
        "usage record: names the call third-party course and research code makes, as written there",
    ),
    "notebooks/audit/07_intervention.ipynb": (
        frozenset({"tl_moved"}),
        "audit checklist/prose records the former replay-family spellings as removed",
    ),
    "notebooks/audit/12_validation_stats_reporting.ipynb": (
        frozenset({"tl_moved"}),
        "audit checklist/prose records the former record_span spelling as removed",
    ),
    "scripts/checks/deprecation_inventory.py": (
        frozenset({"ALL"}),
        "the package deprecation scanners recognize the deleted helper names",
    ),
    "tests/test_api_surface_deprecation.py": (
        frozenset({"ALL"}),
        "absence pins enumerate the removed spellings to assert they raise",
    ),
    "tests/test_capture_unification_p7.py": (
        frozenset({"keep_op"}),
        "pytest.raises absence pin: removed keep_op/keep_module fail loudly",
    ),
    "tests/test_backward.py": (
        frozenset({"perturb"}),
        "pytest.raises absence pin: perturb_saved_grads kwarg is deleted",
    ),
    "tests/test_node_modes.py": (
        frozenset({"node_style_domain"}),
        "pytest.raises absence pin: 'vision'/'attention' presets refuse typed",
    ),
    "notebooks/audit/09_fastlog_record.ipynb": (
        frozenset({"keep_op"}),
        "audit cell demos the removal: try/except TypeError on keep_op=",
    ),
    "torchlens/_deprecations.py": (
        frozenset({"machinery"}),
        "module docstring's historical note names the deleted helpers",
    ),
    # AGENTS.md and torchlens/AGENTS.md no longer carry this prose directly (2026-10-01
    # docs move: "docs: move agent reference material out of startup instructions" /
    # "docs: reserve nested instruction budget for module rules") -- it lives in the
    # docs/internal/agent-reference/ pages below, each row keeping the SAME allowed group(s).
    "docs/internal/agent-reference/package/public-surface.md": (
        frozenset({"keep_op"}),
        "removal-record prose: keep_op/keep_module raise TypeError "
        "(moved from torchlens/AGENTS.md)",
    ),
    "docs/internal/agent-reference/critical-invariants.md": (
        frozenset({"keep_op"}),
        "removal-record prose: keep_op/keep_module raise TypeError (moved from AGENTS.md)",
    ),
    "docs/internal/agent-reference/current-2-x-surface.md": (
        frozenset({"patch"}),
        "removal-record prose: wrap_torch(patch_policy=, patch_modules=) are deprecated "
        "no-ops (moved from AGENTS.md)",
    ),
    "docs/internal/agent-reference/keep-the-glossary-docs-in-lockstep-with-code-locked.md": (
        frozenset({"paper_era"}),
        "docs-lockstep incident's historical reference (moved from AGENTS.md)",
    ),
    "scripts/checks/removed_spelling_lint.py": (
        frozenset({"ALL"}),
        "this lint's own ledger",
    ),
    "torchlens/__init__.py": (
        frozenset({"paper_era"}),
        "teaching redirect table: the paper-era rows raise a typed "
        "facade_redirect AttributeError naming the canonical home (AUD-CODE "
        "3.14; GATE-FIX row 1) -- a redirect for a removed name is the table's "
        "purpose, never a resurrection; tests/test_api_surface_deprecation.py pins them",
    ),
    "tests/test_packaging_docs_a12.py": (
        frozenset({"tl_moved"}),
        "sibling removed-spelling scanner over docs/examples cells; naming "
        "old spellings (tl.StreamingOptions needle) is its job",
    ),
    "tests/test_options_codemod.py": (
        frozenset({"trace_flat", "options_flat"}),
        "migration codemod fixtures: the removed CaptureOptions(layers_to_save=...) "
        "spelling is the input the codemod rewrites; rewriting it is its job",
    ),
    "tools/codemods/r2_options.py": (
        frozenset({"options_flat"}),
        "the codemod's own docstring names the CaptureOptions(layers_to_save=...) "
        "spelling it rewrites",
    ),
    "torchlens/_utils/facade.py": (
        frozenset({"options_flat"}),
        "docstring of the typed removed-keyword redirect names the "
        "CaptureOptions(output_style=...) spelling it refuses",
    ),
    "docs/internal/reference/name_index.md": (
        frozenset({"options_flat"}),
        "removal-record prose: the name index names the removed CaptureOptions "
        "fields beside their facade_redirect replacements",
    ),
}


def _in_scan_scope(rel: str) -> bool:
    """Return whether a tracked path is inside the lint's sweep boundary."""

    return rel.endswith(_SCAN_SUFFIXES)


def _tracked_scan_files() -> list[Path]:
    """Return the tracked text files in scan scope."""

    try:
        listing = subprocess.run(
            ["git", "ls-files"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - non-checkout run
        raise AssertionError("removed-spelling lint requires a git checkout")  # noqa: B904
    return [_REPO_ROOT / rel for rel in listing.splitlines() if _in_scan_scope(rel)]


def _scan_file(path: Path, text: str) -> list[tuple[str, int, str]]:
    """Return (group, line_number, line) violations for one file's text."""

    violations: list[tuple[str, int, str]] = []
    for group, pattern in _FORBIDDEN.items():
        if not any(needle in text for needle in _NEEDLES[group]):
            continue
        for match in pattern.finditer(text):
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.start())
            line = text[line_start : line_end if line_end != -1 else len(text)]
            if group == "trace_flat" and _GROUPED_OPTION_LINE.search(line):
                continue
            line_number = text.count("\n", 0, match.start()) + 1
            violations.append((group, line_number, line.strip()))
    return violations


def _relative(path: Path) -> str:
    return path.relative_to(_REPO_ROOT).as_posix()


def check_no_removed_spelling_creeps_back() -> None:
    """Every hit outside the audited ledger is a resurrection defect."""

    offenders: list[str] = []
    matched_allowlist_groups: dict[str, set[str]] = {}
    for path in _tracked_scan_files():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except (OSError, IsADirectoryError):  # pragma: no cover - racing deletion
            continue
        hits = _scan_file(path, text)
        if not hits:
            continue
        rel = _relative(path)
        allowed_groups, _reason = _ALLOWED.get(rel, (frozenset(), ""))
        for group, line_number, line in hits:
            if "ALL" in allowed_groups or group in allowed_groups:
                matched_allowlist_groups.setdefault(rel, set()).add(group)
                continue
            offenders.append(f"{rel}:{line_number} [{group}] {line[:160]}")
    assert not offenders, (
        "Removed spellings crept back (Batch-8 full shim deletion; "
        "docs/reference/deprecations.md names each canonical replacement). "
        "Migrate the site to the canonical spelling -- or, ONLY for an audited "
        "history record / removal-record prose / raises-pin, add a ledger row "
        "here with its reason:\n    " + "\n    ".join(offenders)
    )

    stale = [
        f"{rel} (reason: {_ALLOWED[rel][1]})"
        for rel in _ALLOWED
        if rel not in matched_allowlist_groups and rel != "scripts/checks/removed_spelling_lint.py"
    ]
    assert not stale, (
        "Stale allowlist rows (file no longer matches any forbidden pattern); "
        "prune them so the ledger stays honest:\n    " + "\n    ".join(stale)
    )


def check_lint_is_red_capable() -> None:
    """The scanner actually detects a planted resurrection per group shape."""

    with tempfile.TemporaryDirectory() as tmp:
        _check_lint_is_red_capable(Path(tmp))


def _check_lint_is_red_capable(tmp_path: Path) -> None:
    """Plant one resurrection per group under ``tmp_path`` and demand a hit."""

    planted = {
        "machinery": "from torchlens._deprecations import warn_deprecated_alias\n",
        "paper_era": "log = tl.log_forward_pass(model, x)\n",
        "tl_moved": "spec = tl.load_intervention_spec(path)\n",
        "methods": "trace.replay(strict=True)\n",
        "trace_flat": 'log = tl.trace(model, x, layers_to_save="all")\n',
        "options_flat": "capture = tl.options.CaptureOptions(layers_to_save='none')\n",
        "keep_op": "rec = tl.record(model, x, keep_op=tl.func('relu'))\n",
        "patch": "tl.wrap_torch(patch_policy='detached')\n",
        "perturb": "validate_backward_pass(model, x, perturb_saved_grads=True)\n",
        "vis_opt": "log.draw(vis_opt='rolled')\n",
        "draw_highlight": 'trace.draw(highlight="interventions")\n',
        "buffers_bool": "log.draw(show_buffers=True)\n",
        "node_style_domain": "log.draw(node_style='vision')\n",
        "inert_opts": "opts = SaveOptions(output_dir='out')\n",
        "batch2_report": 'payload = trace.explain(format="json")\n',
        "r1_renames": "from torchlens import Bytes, Duration, Flops, Macs, Quantity\n",
        "runnable_package": "from torchlens._runnable_state import prepare_runnable_state\n",
        "root_doors": "tl.save(trace, path)\n",
        "attach_hooks": "handle = trace.attach_hooks(tl.func('relu'), hook)\n",
    }
    assert set(planted) == set(_FORBIDDEN)
    assert set(_NEEDLES) == set(_FORBIDDEN), "every group needs a needle row"
    for group, snippet in planted.items():
        target = tmp_path / f"planted_{group}.py"
        target.write_text(snippet, encoding="utf-8")
        hits = _scan_file(target, snippet)
        assert any(hit_group == group for hit_group, _, _ in hits), (
            f"scanner failed to flag the planted {group} resurrection: {snippet!r}"
        )

    # push/push_from/attach_hooks folded into do: each spelling must reach the
    # regex through the needle prefilter on its own (no other needle present).
    for resurrected in (
        "edited.push()\n",
        "edited.push_from(site)\n",
        "edited.attach_hooks(tl.func('relu'), tl.zero_ablate())\n",
    ):
        hits = _scan_file(tmp_path / "planted_methods_do_fold.py", resurrected)
        assert any(group == "methods" for group, _, _ in hits), resurrected
    for canonical in (
        "edited.do(tl.func('relu'), tl.zero_ablate())\n",
        "edited.pushed_sites\n",
    ):
        assert not _scan_file(tmp_path / "canonical_methods_do_fold.py", canonical), canonical

    resurrected = "nodes = tl.bridge.profiler.execution_trace(trace, path)\n"
    hits = _scan_file(tmp_path / "planted_execution_trace.py", resurrected)
    assert any(group == "batch2_report" for group, _, _ in hits)

    for resurrected in (
        "size = tl.Bytes(2048)\n",
        "from torchlens import (\n    Quantity,\n)\n",
        "print(trace_bwd.grad_fns)\n",
        "except attr.AttributionError as exc:\n",
        "except tl.attribution.AttributionError as exc:\n",
        "sub = table.for_target(target_id)\n",
    ):
        hits = _scan_file(tmp_path / "planted_r1_renames.py", resurrected)
        assert any(group == "r1_renames" for group, _, _ in hits), resurrected
    for canonical in (
        "from torchlens.types import Bytes, Duration, Flops, Macs, Quantity\n",
        "size = torchlens.types.Bytes(2048)\n",
        "print(trace_bwd.autograd.grad_fns)\n",
        "aligned = bundle.grad_fns\n",
        "except tl.errors.AttributionError as exc:\n",
        "sub = table.target(target_id)\n",
    ):
        assert not _scan_file(tmp_path / "canonical_r1_renames.py", canonical), canonical

    for resurrected in (
        "monkeypatch.setattr(torchlens._runnable_execution, 'x', 1)\n",
        "SOURCE = 'torchlens/_runnable_seam.py'\n",
    ):
        hits = _scan_file(tmp_path / "planted_runnable_package.py", resurrected)
        assert any(group == "runnable_package" for group, _, _ in hits), resurrected
    for canonical in (
        "from torchlens._runnable.state import prepare_runnable_state\n",
        "from torchlens._runnable import ReadinessReport\n",
        "SOURCE = 'torchlens/_runnable/seam.py'\n",
        "trace._runnable_path_faithfulness\n",
    ):
        assert not _scan_file(tmp_path / "canonical_runnable_package.py", canonical), canonical

    for resurrected in (
        "edited = tl.swap_with(donor)\n",
        "cap = tl.options.CaptureOptions(intervention_ready=True)\n",
        "torchlens.save(trace, str(path))\n",
    ):
        hits = _scan_file(tmp_path / "planted_root_doors.py", resurrected)
        assert any(group == "root_doors" for group, _, _ in hits), resurrected
    for canonical in (
        "trace.save(str(path))\n",
        "from torchlens.intervention._helpers import swap_with\n",
        "trace.save_intervention(path)\n",
        "code = 'trace_not_intervention_ready'\n",
        "cap = tl.options.CaptureOptions(replayable=True)\n",
    ):
        assert not _scan_file(tmp_path / "canonical_root_doors.py", canonical), canonical

    for resurrected in (
        "fork.attach_hooks(tl.label('relu_1:1'), hook)\n",
        "``Trace.attach_hooks`` stages a sticky hook\n",
        "Remedy: detach and attach_hooks() again\n",
    ):
        hits = _scan_file(tmp_path / "planted_attach_hooks.py", resurrected)
        assert any(group == "attach_hooks" for group, _, _ in hits), resurrected
    for canonical in (
        "trace.do(tl.func('relu'), hook, model=model, inputs=x)\n",
        "trace._attach_hooks(site, hook, confirm_mutation=True)\n",
        "return _doors.intervention()._trace_hooks.attach_hooks(trace, site)\n",
        "def attach_hooks(trace, site, hook):\n",
        'record_operation(trace, "attach_hooks", hook_count=1)\n',
        "def test_attach_hooks_on_a_gradient_site_registers_only() -> None:\n",
    ):
        assert not _scan_file(tmp_path / "canonical_attach_hooks.py", canonical), canonical
    for rel in (".github/workflows/nightly.yml", ".pre-commit-config.yaml", "docs/_site_map.yaml"):
        assert _in_scan_scope(rel), f"workflow and config files are in scan scope: {rel}"
    for rel in ("pyproject.toml", "docs/images/x.png", ".github/CODEOWNERS"):
        assert not _in_scan_scope(rel), f"not a text surface the lint sweeps: {rel}"
    grouped = "capture = tl.options.CaptureOptions(save_args=True)\n"
    assert not _scan_file(tmp_path / "grouped.py", grouped), (
        "a surviving CaptureOptions field must not match options_flat"
    )
    clean = 'log = tl.trace(model, x, save="all")\n'
    assert not _scan_file(tmp_path / "clean.py", clean), (
        "grouped-option spelling must not false-positive"
    )


CHECKS = (
    check_no_removed_spelling_creeps_back,
    check_lint_is_red_capable,
)


def main() -> int:
    """Run every removed_spelling_lint check and return the exit status."""

    return run_checks("removed_spelling_lint", CHECKS)


if __name__ == "__main__":
    sys.exit(main())
