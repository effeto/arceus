# What every setup test shares; source it after setting T (the test's own temp folder).
#   check "what is true" '<shell condition>'   prints ok or FAIL, and counts the FAILs
#   finish                                     says how it went and exits 1 if anything failed
fails=0
check() { if eval "$2"; then printf 'ok   %s\n' "$1"; else printf 'FAIL %s\n' "$1"; fails=$((fails + 1)); fi; }
finish() {
  [ "$fails" = 0 ] && { echo "all passed"; exit 0; }
  echo "$fails failed"; exit 1
}
