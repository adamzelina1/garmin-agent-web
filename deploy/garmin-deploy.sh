#!/bin/bash
# Deploy from GitHub (origin/main) if it changed. Runs from the server's checkout
# as the deploy user (in the docker group), every 5 minutes via garmin-deploy.timer.
#   garmin-deploy          deploy only if GitHub has new commits
#   garmin-deploy --force  rebuild and restart even if up to date (or failed before)
# Builds while the old container keeps serving, then health-checks the new one and
# rolls back to the previous commit if it does not start or fails the check. That
# commit is then skipped until GitHub has a newer one. A failed build is retried on
# the next run: it may be a network blip, and the old container is untouched.
# Changes to deploy/systemd/ or deploy/duckdns/ also need: sudo deploy/install.sh
#
# Wrapped in a function so bash has parsed it all before `git reset` rewrites it.

main() {
    set -euo pipefail
    cd "$(dirname "$(readlink -f "$0")")/.."

    exec 9> /tmp/garmin-deploy.lock
    flock -n 9 || { echo "another deploy is running"; return 0; }

    git fetch -q origin main
    local old new failed_file
    failed_file=$(git rev-parse --git-dir)/garmin-deploy-failed
    old=$(git rev-parse HEAD)
    new=$(git rev-parse origin/main)

    if [ "$old" = "$new" ] && [ "${1:-}" != "--force" ]; then
        echo "up to date ($(git rev-parse --short HEAD))"
        return 0
    fi

    if [ "$(cat "$failed_file" 2> /dev/null)" = "$new" ] && [ "${1:-}" != "--force" ]; then
        echo "skipping $(git rev-parse --short "$new"): it failed before (push a fix, or run with --force)"
        return 0
    fi

    echo "deploying $(git rev-parse --short "$old") -> $(git rev-parse --short "$new")"
    git log --oneline "$old..$new" || true

    healthy() {
        local _
        for _ in $(seq 1 30); do
            curl -fsS -o /dev/null --max-time 3 http://127.0.0.1:8000/ && return 0
            sleep 2
        done
        return 1
    }

    rollback() {
        echo "ROLLING BACK to $(git rev-parse --short "$old")"
        echo "$new" > "$failed_file"
        git reset -q --hard "$old"
        docker compose up -d --build || true  # the health check reports the outcome
        if healthy; then echo "rollback OK"; else echo "ROLLBACK ALSO UNHEALTHY - check: docker logs garmin-server"; fi
        exit 1
    }

    git reset -q --hard "$new"
    docker compose build -q server || { echo "BUILD FAILED"; git reset -q --hard "$old"; exit 1; }
    docker compose up -d || { echo "START FAILED"; rollback; }
    healthy || { echo "HEALTH CHECK FAILED"; docker logs --tail 30 garmin-server || true; rollback; }
    rm -f "$failed_file"
    docker image prune -f > /dev/null
    # Every build adds layers to the cache; keep one week, so it can't grow forever.
    docker builder prune -f --filter until=168h > /dev/null
    if ! git diff --quiet "$old" "$new" -- deploy/systemd deploy/duckdns; then
        echo "NOTE: deploy/systemd or deploy/duckdns changed; run: sudo $PWD/deploy/install.sh"
    fi
    echo "deployed $(git rev-parse --short HEAD) OK"
}

main "$@"; exit $?
