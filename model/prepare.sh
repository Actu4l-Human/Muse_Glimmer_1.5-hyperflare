# Sourced by scripts/prepare.sh. model/config.sh planned the profile (plan_*).
model_export_plan() {
  view=$plan_view
  export_args=("${plan_export_args[@]}")
  # The export's capacity is the profile's, independent of the serving PARALLEL.
  PARALLEL=$plan_slots
  glimmer_ignition=$ignition
  if [[ -n $plan_experiment ]]; then
    # Replace only the executable; model/tools/glimmer_prepare.py keeps the arguments.
    ignition="$PWD/model/scripts/glimmer-ignition"
  fi
}

model_dry_run_notes() {
  log "Would verify $PINNED_MODEL@$PINNED_REVISION in $HF_CACHE/hub (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"
  if (( plan_drafts )); then log 'Would verify the pinned Glimmer assistant and link it as <view>/assistant'; fi
  if [[ -n $plan_experiment ]]; then log "Would run the $plan_experiment experiment through model/scripts/glimmer-ignition"; fi
}

model_verify_assets() {
  "$launcher_python" -IB model/tools/glimmer_prepare.py verify "$glimmer_ignition"
}

model_kernel_cache() {
  printf 'kernels-%s\n' "${STACK_RELEASE//./}"
}