#!/bin/bash
# Pin declutter loop (scan -> plan -> push -> track update / rescan), sourced by mpc_free_space_session.sh (pinpush
# --pin-hint auto) and by the offline end-to-end test (scripts/sim/declutter_e2e.sh). Moved out of the session on
# 2026-11-19 so the test runs the SAME bash: the robot / camera steps are hooks,
#   SCAN_CMD (default: python3 -u $HERE/tool_session_real.py)  called as: $SCAN_CMD pinsee --out DIR --tool T ...
#   PUSH_CMD (default: python3 -u $HERE/push_c3plus_real.py)   called as: $PUSH_CMD --out DIR <runner args>
# Needs HERE, D, LOG, PIN_DEFAULTS (array); args = the pinpush runner args.
declutter_loop() {
    [ ${#SCAN_CMD[@]} -gt 0 ] || SCAN_CMD=(python3 -u "$HERE/tool_session_real.py")
    [ ${#PUSH_CMD[@]} -gt 0 ] || PUSH_CMD=(python3 -u "$HERE/push_c3plus_real.py")
    TOOL_ARG=$(echo " $* " | grep -oE -- " --tool [^ ]+" | awk '{print $2}')
    # Re-scan only when needed (user 2026-11-18): after a push that reached its goal with no possible contact with the other
    # pins (pin_update.py: swept pin footprint + low pusher >= 3 mm from every other pin), the pushed pin's tracked pose
    # replaces its old one and the next push plans on that list; any possible contact / miss / abort / stale track -> scan.
    # "Done" on a tracked list is always confirmed by a scan.
    # Run PLAN (user 2026-11-19, pin_plan.py, PIN_PLAN=0 = off): numbered pins, the whole push sequence planned on each
    # trusted list (scan); after a push the next step is re-checked on the updated (tracked) list and the rest is only
    # re-planned when that step is no longer valid. plan.png (scan / push dirs) and final_graspable.png show what the
    # planner believes; the last one is written whenever the loop ends.
    GM_ARGS=(); STRICT_DONE=""; ROI_ARGS=(); FAILS=0; i=0; NEED_SCAN=1; NSCAN=0; PJ=""; PLAN=""; LAST_AFTER=""; LEARN_FROM=""; PLAN_DONE=0
    # PIN_PLAN_ARGS: extra pin_plan.py arguments (2026-11-25, e.g. "--seq --search-c-cont 5 --search-c-turn 12")
    PLAN_ARGS=(${PLANNER:+--planner "$PLANNER"} ${PIN_PLAN_ARGS:-} $([ "${DECLUTTER_AVOID:-0}" = 1 ] && echo --avoid "$D/avoid.json") --tool-r "$(python3 -c "import yaml; print(yaml.safe_load(open('$(echo " $* " | grep -oE -- " --tool [^ ]+" | awk '{print $2}')'))['radius'])" 2>/dev/null || echo 0.0031)")
    record_avoid() {   # avoid.json += {end, target} of push $i (pin_plan --avoid: the same push is not planned again)
      python3 - "$D/push_$i" "$D/avoid.json" <<'PYEOF'
import json, os, sys
import numpy as np
d, f = sys.argv[1], sys.argv[2]
try:
    s = json.load(open(os.path.join(d, "summary.json")))
    z = np.load(os.path.join(d, "traj.npz"), allow_pickle=True)
    rec = dict(end=[float(v) for v in z["obj"][-1][:2]], target=[float(v) for v in s["declutter"]["target"][:2]])
    L = json.load(open(f)) if os.path.exists(f) else []
    json.dump(L + [rec], open(f, "w"), indent=1)
    print(f"=== avoid list: + pin at ({rec['end'][0]:.3f}, {rec['end'][1]:.3f}) -> ({rec['target'][0]:.3f}, "
          f"{rec['target'][1]:.3f})", flush=True)
except Exception as e:
    print(f"=== avoid list: not recorded ({e})", flush=True)
PYEOF
    }
    pin_plan() {   # pins.json, out plan.json, title, extra args
      [ "${PIN_PLAN:-1}" = 1 ] || return 0
      python3 -u "$HERE/pin_plan.py" --pins "$1" --out "$2" --img "${2%.json}.png" --title "$3" --zed-dir "$D/zed" \
        ${PLAN:+--prev "$PLAN"} "${PLAN_ARGS[@]}" "${@:4}" 2>&1 | tee -i -a "$LOG/c3push.out"
      [ -f "$2" ] && PLAN="$2"
    }
    while [ $i -lt "${PIN_LOOP:-8}" ]; do
      SRC_ARGS=()
      if [ "${PIN_SCAN:-1}" = 1 ]; then
        if [ $NEED_SCAN = 1 ]; then
          NSCAN=$((NSCAN + 1))
          echo "=== declutter scan $NSCAN -> $D/scan_$NSCAN"
          # the plan runs inside the scan, right after its solve, while the arm goes home (PINSEE_THEN); if no plan.json
          # comes back the loop plans here as before
          PLN="$D/scan_$NSCAN/plan.json"; rm -f "$PLN"
          if [ "${PIN_PLAN:-1}" = 1 ]; then
            PT=(python3 -u "$HERE/pin_plan.py" --pins "$D/scan_$NSCAN/pinsee/pins.json" --out "$PLN" --img "${PLN%.json}.png"
                --title "$(basename "$D") scan $NSCAN" --zed-dir "$D/zed" ${PLAN:+--prev "$PLAN"} "${PLAN_ARGS[@]}")
            [ -n "$LAST_AFTER" ] && [ -f "$LAST_AFTER" ] && PT+=(--ref-pins "$LAST_AFTER")
            [ "$PLAN_DONE" = 1 ] && PT+=(--done)
            export PINSEE_THEN="$(printf '%q ' "${PT[@]}")"
          fi
          export PINSEE_END=${PIN_SCAN_END:-hover}       # scan ends hovering over the cluster, not at home (PIN_SCAN_END=home)
          for _try in 1 2; do
            "${SCAN_CMD[@]}" pinsee --out "$D/scan_$NSCAN" --tool "$TOOL_ARG" --zed-dir "$D/zed" \
              --zed-fresh 15 ${PJ:+--known-pins "$PJ"} 2>&1 | tee -i -a "$LOG/scan.out"
            # the scan process sometimes sees no /joint_states within 20 s at start (DDS discovery, as the push runner
            # above; pinpush_0937 scan 3 after pinverify: robot fine, session stopped) -> nothing moved, retry once
            if [ $_try = 1 ] && [ ! -f "$D/scan_$NSCAN/pinsee/pins.json" ] && tail -4 "$LOG/scan.out" | grep -q "ABORT: no /joint_states"; then
              echo "=== scan $NSCAN: no /joint_states at start (nothing moved) -> retrying once"; sleep 3; continue
            fi
            break
          done
          PJ="$D/scan_$NSCAN/pinsee/pins.json"
          if [ ! -f "$PJ" ] || ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$PJ')).get('ok') else 1)"; then
            echo "=== stopped: scan $NSCAN not trusted or failed (see $D/scan_$NSCAN/pinsee)"; break
          fi
          unset PINSEE_THEN
          # online perception error model (pin_update.py --learn): this scan is ground truth for the last push's track
          [ -n "$LEARN_FROM" ] && [ -f "$LEARN_FROM" ] && \
            python3 -u "$HERE/pin_update.py" --learn --pins "$LEARN_FROM" --scan "$PJ" 2>&1 | tee -i -a "$LOG/c3push.out"
          LEARN_FROM=""                                  # only the push RIGHT before this scan
          if [ "${PIN_PLAN:-1}" = 1 ] && [ -f "$PLN" ]; then
            PLAN="$PLN"                                      # planned inside the scan (arm going home)
          else
            pin_plan "$PJ" "$PLN" "$(basename "$D") scan $NSCAN" \
              $([ -n "$LAST_AFTER" ] && [ -f "$LAST_AFTER" ] && echo --ref-pins "$LAST_AFTER") \
              $([ "$PLAN_DONE" = 1 ] && echo --done)
          fi
          PLAN_DONE=0
        else
          echo "=== no rescan: planning on the tracked pin list $PJ"
        fi
        SRC_ARGS=(--pins-json "$PJ")
        [ "${PIN_PLAN:-1}" = 1 ] && [ -n "$PLAN" ] && SRC_ARGS+=(--push-plan "$PLAN")
      fi
      i=$((i + 1)); LEARN_FROM=""                   # a new push: only ITS tracked list may be learned from
      echo "=== declutter push $i (${PIN_LOOP:-8} max) -> $D/push_$i"
      # no --clear-pose when the pins come from the wrist scan (it was for the ZED-only loop: the next ZED still had to
      # see the table); the next push starts from the lifted end pose, a scan goes home itself (user, pinpush_1254)
      CLR=(); [ "${PIN_SCAN:-1}" = 1 ] || CLR=(--clear-pose 0.31,0.0,0.30)
      "${PUSH_CMD[@]}" --out "$D/push_$i" "${PIN_DEFAULTS[@]}" --zed-fresh 15 \
        "${CLR[@]}" "${ROI_ARGS[@]}" "${SRC_ARGS[@]}" "$@" "${GM_ARGS[@]}" 2>&1 | tee -i -a "$LOG/c3push.out"
      # the runner sometimes does not see /joint_states within 20 s at start (DDS discovery; pinpush_1321 push 3, 1313):
      # it exits before any motion -> retry the same push once
      if [ ! -f "$D/push_$i/summary.json" ] && tail -3 "$LOG/c3push.out" | grep -q "no /joint_states" && [ "${JS_RETRY:-0}" = 0 ]; then
        JS_RETRY=1; echo "=== push $i: no /joint_states at start (nothing moved) -> retrying once"; i=$((i - 1)); sleep 3; continue
      fi
      JS_RETRY=0
      RES=$(python3 - "$D/push_$i/summary.json" <<'PYEOF'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    print("error none"); sys.exit()
if s.get("nothing_to_do"):
    print("done none" if s.get("n_graspable", 0) >= s.get("n_pins", 0) else
          f"stuck none {s.get('n_graspable')}/{s.get('n_pins')}"); sys.exit()
P = s.get("zed_pins") or []
roi = "none"
if P:
    xs, ys = [p[0] for p in P], [p[1] for p in P]
    roi = f"{max(0.30, min(xs) - 0.08):.3f},{min(0.70, max(xs) + 0.08):.3f},{max(-0.30, min(ys) - 0.08):.3f},{min(0.30, max(ys) + 0.08):.3f}"
r = s.get("results") or []
nb = (s.get("stop") or {}).get("reason") == "neighbour"
ab = str(s.get("aborted") or "")
# (src-pa 12-03, pinpush_1601_2) "wrist track ... from the chosen pin ... no contact made": the list pose of the chosen
# pin is stale (moved by an earlier collision) and nothing was touched -> recoverable: rescan + replan
st_ = ("nocontact" if ("no contact made" in ab and "wrist track" in ab) else "aborted") if ab else \
    ("reached" if r and r[0].get("success") else "neighbour" if nb else "missed")
print(st_ + " " + roi)
PYEOF
)
      STATE=${RES%% *}; R=${RES#* }
      if [ "$STATE" = stuck ]; then            # no valid push although pins are blocked: confirm with a scan, then stop
        NG=${R#* }; R=none; i=$((i - 1))
        if [ "${PIN_SCAN:-1}" = 1 ] && [ $NEED_SCAN = 0 ]; then
          echo "=== planner: no valid push on the TRACKED list ($NG graspable) -> confirming with a scan"; NEED_SCAN=1; continue
        fi
        echo "=== DECLUTTER STOPPED: no valid push left, $NG pins graspable after $i pushes ($NSCAN scans)"; break
      fi
      [ "$STATE" != done ] && PLAN_DONE=1      # the plan's first step was executed (or tried): drop it at the next plan
      echo "=== push $i: $STATE"
      [ "$R" != none ] && ROI_ARGS=(--zed-roi "$R")
      if [ "$STATE" = done ]; then
        i=$((i - 1))                                       # no push happened
        if [ "${PIN_SCAN:-1}" = 1 ] && [ $NEED_SCAN = 0 ]; then
          # ending decisions always on a scan (e2e rescan_ab, 2026-11-20: trusting the tracked list for "done" ended 2
          # of 12 runs with a pin truly blocked); mid-run rescans are uncertainty-based (pin_update.py)
          echo "=== planner: all graspable on the TRACKED list -> confirming with a scan"; NEED_SCAN=1; continue
        fi
        # final check under the scan's uncertainty (2026-11-20): a pin right at the 12 mm limit can be blocked in truth
        # (e2e 1106 seed 1) -> once, plan on with margin + 1.3 sigma_scan so the borderline pins get one more push
        if [ "${PIN_SCAN:-1}" = 1 ] && [ -z "${STRICT_DONE:-}" ] && [ -n "$PJ" ]; then
          python3 -u "$HERE/pin_update.py" --check-robust --pins "$PJ" 2>&1 | tee -i -a "$LOG/c3push.out"
          if [ "${PIPESTATUS[0]}" != 0 ]; then
            STRICT_DONE=1; GM_ARGS=(--grasp-margin "${STRICT_MARGIN:-0.0133}"); PLAN_ARGS+=("${GM_ARGS[@]}")
            echo "=== final check: borderline pins -> planning on with grasp margin ${STRICT_MARGIN:-0.0133}"
            pin_plan "$PJ" "$D/plan_strict.json" "$(basename "$D") strict margin" && PLAN="$D/plan_strict.json"; NEED_SCAN=0
            continue
          fi
        fi
        echo "=== DECLUTTER DONE: every pin graspable after $i pushes ($NSCAN scans)"; break
      fi
      FORCE_SCAN=0
      case "$STATE" in
        nocontact)
          NOCONTACT=$((${NOCONTACT:-0} + 1))
          if [ "$NOCONTACT" -gt 2 ]; then echo "=== stopped: 3 stale-pin aborts in a row (see $D/push_$i)"; break; fi
          echo "=== push $i: chosen pin not where the list says (no contact made) -> full scan + replan"
          FORCE_SCAN=1 ;;
        aborted|error) echo "=== stopped: push $i $STATE (see $D/push_$i)"; break ;;
        missed)
          if [ "${DECLUTTER_MISS:-stop2}" = avoid ]; then
            # (opt-in 2026-12-15, H1 preset) the sim's rule (s1_planner.PlanPushGoalSetter.report): a push that missed its
            # goal is remembered (targets within 15 mm are skipped for that pin) and the loop goes on, up to PIN_LOOP
            echo "=== push $i missed its goal -> avoid list, continue (DECLUTTER_MISS=avoid)"; record_avoid
          else
            FAILS=$((FAILS + 1)); [ $FAILS -ge 2 ] && { echo "=== stopped: 2 pushes missed their goal"; break; }
          fi ;;
        # neighbour stop: the push was stopped on purpose (contact / track swap), not a failed push -> rescan + replan
        # (declutter_e2e batch1: two neighbour stops in a row ended 2 of 4 runs as "2 pushes missed")
        neighbour)
          # contact with another pin: that pin may have moved too, but the tracked list only updates the pushed pin
          # (pinpush_1601_2: push 3 shoved a neighbour, push 4 chose it at its stale pose -> abort) -> always rescan
          FORCE_SCAN=1
          if [ "${DECLUTTER_AVOID:-0}" = 1 ]; then      # remember it: the planner must not plan the same push again
            record_avoid
          fi ;;
        reached) FAILS=0 ;;
      esac
      NEED_SCAN=1
      if [ "${PIN_SCAN:-1}" = 1 ] && [ -n "$PJ" ]; then
        python3 -u "$HERE/pin_update.py" --pins "$PJ" --push "$D/push_$i" --out "$D/push_$i/pins_after.json" \
          2>&1 | tee -i -a "$LOG/c3push.out"
        PU_RC=${PIPESTATUS[0]}                   # read FIRST: any command in between resets PIPESTATUS (pinpush_1310)
        LAST_AFTER="$D/push_$i/pins_after.json"; LEARN_FROM="$LAST_AFTER"
        [ "$STATE" != nocontact ] && NOCONTACT=0
        [ "$FORCE_SCAN" = 1 ] && { PU_RC=4; echo "=== push $i: another pin may have moved -> full scan"; }   # 4: not 0 (trust) / 3 (verify)
        [ "$PU_RC" = 0 ] && { NEED_SCAN=0; PJ="$D/push_$i/pins_after.json";
          pin_plan "$PJ" "$D/push_$i/plan.json" "$(basename "$D") after push $i (tracked list)" --done; PLAN_DONE=0; }
        # PIN_VERIFY=1 (2026-11-23): pin_update rc 3 = the rescan is only due to a contact -> one wrist look at the
        # touching pins (tool_session_real.py pinverify, ~10 s) instead of the full scan (~80 s); not verified -> scan
        if [ "$PU_RC" = 3 ] && [ "${PIN_VERIFY:-0}" = 1 ]; then
          echo "=== push $i: contact -> quick wrist check of the touching pins instead of a full scan"
          "${SCAN_CMD[@]}" pinverify --out "$D/push_$i" --tool "$TOOL_ARG" \
            --verify-pins "$D/push_$i/pins_after.json" 2>&1 | tee -i -a "$LOG/scan.out"
          VRC=${PIPESTATUS[0]}
          if [ "$VRC" = 0 ] && [ -f "$D/push_$i/verify/pins.json" ]; then
            NEED_SCAN=0; PJ="$D/push_$i/verify/pins.json"
            pin_plan "$PJ" "$D/push_$i/plan.json" "$(basename "$D") after push $i (verified list)" --done; PLAN_DONE=0
          else
            echo "=== push $i: not verified (rc $VRC) -> full scan"
          fi
        fi
        # (src-pa 2026-12-03, pinpush_1147_2) two pins cannot overlap: a list where they do holds a tracker swap or a
        # stale pose (pushes 7 / 8 started inside a neighbour and stopped at once, 0 mm, in a loop) -> full scan
        if [ "$NEED_SCAN" = 0 ] && [ -n "$PJ" ] && python3 - "$PJ" "$HERE" <<'PYEOF'
import json, sys
try:
    import os
    sys.path.insert(0, os.path.join(sys.argv[2], "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import declutter as DC
    P = [tuple(q["pose"]) if isinstance(q, dict) else tuple(q) for q in json.load(open(sys.argv[1]))["pins"]]
    bad = [(i, j) for i in range(len(P)) for j in range(i + 1, len(P)) if DC.pins_overlap(P[i], P[j], tol=0.002)]
    if bad:
        print(f"=== pins overlap by > 2 mm in the list: {bad}", flush=True)
        sys.exit(0)
except Exception as e:
    print(f"=== overlap check skipped ({e})", flush=True)
sys.exit(1)
PYEOF
        then
          echo "=== push $i: overlapping pins in $PJ (track swap / stale pose) -> full scan"; NEED_SCAN=1
        fi
      fi
    done
    if [ -n "$PJ" ] && [ -f "$PJ" ]; then
      python3 -u "$HERE/pin_plan.py" --render-only --pins "$PJ" ${PLAN:+--prev "$PLAN"} --out "$D/final_graspable.png" \
        --title "$(basename "$D") END: $(basename "$(dirname "$PJ")")/$(basename "$PJ")" --zed-dir "$D/zed" "${PLAN_ARGS[@]}" \
        && echo "=== what the planner believes at the end: $D/final_graspable.png"
    fi
}
