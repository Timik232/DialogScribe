# DialogScribe deployment runbook

## Hardened stack cutover

1. Stop the existing stack: `docker compose down`.
2. Apply runtime ownership: `sudo chown -R 10001:10003 ./data`.
3. Create the Hugging Face cache with matching ownership:
   `sudo mkdir -p ./hf-cache && sudo chown -R 10001:10003 ./hf-cache`.
4. Keep `./samples` mounted read-only. Render Vault secrets to
   `./vault/secrets/secrets.json`; startup fails closed if it is missing,
   malformed, or empty.
5. Start the stack and verify health and migration logs.

Production cutover happens through the Task 20 canary; do not promote this
stack directly without that canary.

## Ingress architecture

The application is reachable only over the Compose network. Set
`INGRESS_BIND_ADDRESS` and `INGRESS_PORT` for the published nginx listener.
The default binds to loopback. `FRONTEND_URL` is the external origin,
not the address nginx sees as the client.

The nginx entrypoint renders `deploy/ingress-guard.conf` at startup. Set
`INGRESS_PROXY`, `INGRESS_OPERATOR`, `INGRESS_BRIDGE` and `INGRESS_NETWORK`
to the allowed source addresses or CIDRs (one per variable). Unset entries
allow loopback only. Restrict each entry to the actual peer seen by nginx,
including the host gateway if using Docker port forwarding. Other clients
receive 403. Recreate `ingress-guard` after changing the environment.

Set `DIALOGSCRIBE_REPOSITORY` to the registry and image name without the
digest. For builds, `PIP_INDEX_URL` defaults to PyPI; use `PIP_TRUSTED_HOST`
only for an explicitly trusted mirror. If the Jenkins agent uses a different
mount path than the Docker host, set `DIALOGSCRIBE_HOST_WORKSPACE` to its
host-side job directory. The built-in agent can also read these three
non-secret settings from `$JENKINS_HOME/pipelines/dialogscribe-ci/build.env`
as plain `NAME=value` lines. Environment variables take precedence. The job
verifies a workspace marker before cleanup. Keep the inline pipeline in
sync with `Jenkinsfile`.

## Rollback

Revert the compose and image changes to the last known-good revision, then
restore ownership for host data and cache:

```sh
sudo chown -R 10001:10003 ./data
sudo chown -R 10001:10003 ./hf-cache
```

Bring the previous stack back with `docker compose up -d`. Preserve the
read-only samples mount and never copy secrets into the image or repository.
