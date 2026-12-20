set -e
# the plots aren't committed, so a fresh checkout has no _includes folder
mkdir -p _includes
for f in scripts/*.py; do python "$f"; done
