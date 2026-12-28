# Sourced by scripts/config.sh: Muse Glimmer profiles, export plan and core record.
# No side effects: a dry run reads settings and files, and writes nothing.
export FLARE_PROFILE=${FLARE_PROFILE-control}
# Matrix runs keep a profile's own default when PARALLEL was not set explicitly.
export GLIMMER_PARALLEL_EXPLICIT=${PARALLEL-}
_plan=$("$launcher_python" -IB model/tools/glimmer_prepare.py shell) || die 'cannot plan the Glimmer export'
eval "$_plan"
unset _plan
[[ -z $plan_error ]] || die "$plan_error"
export PINNED_MODEL=$plan_model PINNED_REVISION=$plan_revision
# Each export serves at most its own slot count: four, or one for the one-slot trials.
export PARALLEL=${PARALLEL-$plan_slots}
[[ $PARALLEL =~ ^[1-9][0-9]{0,6}$ ]] && (( PARALLEL <= plan_slots )) ||
  die "FLARE_PROFILE=$FLARE_PROFILE supports PARALLEL 1–$plan_slots"
export CORE_MARKER=$plan_marker
exporter_component="exporter-$STACK_RELEASE-glimmer"
unset plan_error plan_model plan_revision