pipeline {
    agent { label 'built-in' }

    options {
        buildDiscarder(logRotator(numToKeepStr: '20'))
        disableConcurrentBuilds()
        skipDefaultCheckout(true)
        timestamps()
        timeout(time: 300, unit: 'MINUTES')
    }

    parameters {
        string(name: 'GIT_URL', defaultValue: 'https://github.com/Timik232/DialogScribe.git', description: 'Repository URL or Jenkins-local Git bundle')
        string(name: 'GIT_REF', defaultValue: 'master', description: 'Branch, tag, or commit to verify')
        booleanParam(name: 'RUN_MODEL_TESTS', defaultValue: false, description: 'Dispatch GPU/HuggingFace/model checks to a dedicated labeled executor')
        booleanParam(name: 'FORCE_NO_CACHE', defaultValue: false, description: 'Rebuild images from scratch regardless of dependency-change detection')
    }

    environment {
        PYTHON_IMAGE = "dialogscribe-ci-python:${BUILD_NUMBER}"
        APP_IMAGE = "dialogscribe-ci-app:${BUILD_NUMBER}"
        NPM_CONFIG_REGISTRY = 'https://registry.npmjs.org'
        JWT_SECRET = 'ci-test-only'
    }

    stages {
        stage('Clean checkout') {
            steps {
                script {
                    // The Docker daemon may see a different path from the Jenkins agent.
                    def settings = sh(returnStdout: true, script: '''
                        set +x
                        file="$JENKINS_HOME/pipelines/dialogscribe-ci/build.env"
                        if [ -r "$file" ]; then
                            grep -E '^(DIALOGSCRIBE_HOST_WORKSPACE|PIP_INDEX_URL|PIP_TRUSTED_HOST)=' "$file" || :
                        fi
                    ''')
                    for (String line : settings.readLines()) {
                        def value = line.substring(line.indexOf('=') + 1)
                        if (line.startsWith('DIALOGSCRIBE_HOST_WORKSPACE=') && !env.DIALOGSCRIBE_HOST_WORKSPACE) {
                            env.DIALOGSCRIBE_HOST_WORKSPACE = value
                        } else if (line.startsWith('PIP_INDEX_URL=') && !env.PIP_INDEX_URL) {
                            env.PIP_INDEX_URL = value
                        } else if (line.startsWith('PIP_TRUSTED_HOST=') && !env.PIP_TRUSTED_HOST) {
                            env.PIP_TRUSTED_HOST = value
                        }
                    }
                    env.HOST_WORKSPACE = env.DIALOGSCRIBE_HOST_WORKSPACE ?: env.WORKSPACE
                }
                sh '''
                    set -eu
                    marker=$(mktemp .checkout-XXXXXXXX)
                    trap 'rm -f -- "$marker"' EXIT
                    docker run --rm \
                        --mount "type=bind,src=$HOST_WORKSPACE,dst=/w" \
                        alpine:3 \
                        sh -c "test -f /w/$marker && chown -R $(id -u):$(id -g) /w && find /w -mindepth 1 -maxdepth 1 -exec rm -rf {} +"
                '''
                sh '''
                    set -eu
                    case "$GIT_URL" in
                        *.tar.gz|*.tgz)
                            tar -xzf "$GIT_URL"
                            ;;
                        *.tar)
                            tar -xf "$GIT_URL"
                            ;;
                        *)
                            git clone --no-tags "$GIT_URL" .
                            case "$GIT_REF" in
                                master) git checkout --detach origin/master ;;
                                *) git checkout --detach "$GIT_REF" ;;
                            esac
                            ;;
                    esac
                    mkdir -p .ci-artifacts
                    chmod 0777 .ci-artifacts
                    echo "$GIT_REF" > .ci-artifacts/verified-commit.txt
                    # Images are built from the layer cache by default. A change to the
                    # dependency manifests or the Dockerfiles only adds --pull (fresh base
                    # image): the affected layers rebuild anyway, cache keys follow file
                    # content. --no-cache is reserved for FORCE_NO_CACHE=true - a manual
                    # switch and the monthly dialogscribe-ci-nocache verification job.
                    NOCACHE_FLAG=""
                    if [ "${FORCE_NO_CACHE:-}" = "true" ]; then
                        NOCACHE_FLAG="--pull --no-cache"
                    elif ! git rev-parse --verify -q origin/master >/dev/null 2>&1; then
                        NOCACHE_FLAG="--pull --no-cache"
                    elif git diff --name-only origin/master...HEAD | grep -qE '^(requirements[^/]*[.]txt|ci/Dockerfile[.]python|Dockerfile|frontend/package(-lock)?[.]json)$'; then
                        NOCACHE_FLAG="--pull"
                    fi
                    echo "$NOCACHE_FLAG" > .ci-artifacts/nocache-flag
                    echo "image build flags: ${NOCACHE_FLAG:---cached}"
                '''
            }
        }

        stage('Secret scan') {
            steps {
                sh '''
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -v "$HOST_WORKSPACE:/repo" \
                        zricethezav/gitleaks:v8.24.3 \
                        dir /repo --redact --no-banner \
                        --report-format=json \
                        --report-path=/repo/.ci-artifacts/gitleaks.json
                '''
            }
        }

        stage('Build Python test image') {
            steps {
                sh '''
                    NOCACHE_FLAG="$(cat .ci-artifacts/nocache-flag)"
                    docker build $NOCACHE_FLAG --build-arg PIP_INDEX_URL --build-arg PIP_TRUSTED_HOST -f ci/Dockerfile.python -t "$PYTHON_IMAGE" .
                '''
            }
        }

        stage('Audit matrix') {
            steps {
                sh '''
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
                        -v "$HOST_WORKSPACE:/workspace" -w /workspace \
                        "$PYTHON_IMAGE" \
                        python tools/validate_audit_matrix.py audit/findings.json \
                        | tee .ci-artifacts/audit-matrix.log
                '''
            }
        }

        stage('Python collection') {
            steps {
                sh '''
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
                        -e JWT_SECRET \
                        -v "$HOST_WORKSPACE:/workspace" -w /workspace \
                        "$PYTHON_IMAGE" \
                        python -m pytest --collect-only -q -p no:cacheprovider \
                        -m "not slow and not requires_gpu and not requires_hf_token and not requires_model" \
                        > .ci-artifacts/python-collection.log
                '''
            }
        }

        stage('Python baseline tests') {
            steps {
                sh '''
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
                        -e JWT_SECRET \
                        -v "$HOST_WORKSPACE:/workspace" -w /workspace \
                        "$PYTHON_IMAGE" \
                        python tools/verify_test_baseline.py \
                        --junit .ci-artifacts/python-tests.xml \
                        -p no:cacheprovider \
                        -m "not slow and not requires_gpu and not requires_hf_token and not requires_model"
                '''
            }
            post {
                always {
                    junit allowEmptyResults: true, skipMarkingBuildUnstable: true, testResults: '.ci-artifacts/python-tests.xml'
                }
            }
        }

        stage('Ruff (Task 1 scope)') {
            steps {
                sh '''
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
                        -v "$HOST_WORKSPACE:/workspace" -w /workspace \
                        "$PYTHON_IMAGE" \
                        python -m ruff check \
                        tools/validate_audit_matrix.py \
                        tools/verify_test_baseline.py \
                        tests/test_audit_matrix.py \
                        tests/test_diarization.py \
                        | tee .ci-artifacts/ruff.log
                '''
            }
        }

        stage('Frontend baseline check and build') {
            steps {
                sh '''
                    # Unit tests (node:test) import .ts sources directly: needs a Node with type stripping
                    # and glob support (>= 22.18). node:20 cannot run them; no node_modules required.
                    rc=0
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e HOME=/tmp \
                        -v "$HOST_WORKSPACE/frontend:/app" -w /app \
                        node:24-slim \
                        node --test 'src/lib/**/*.test.ts' \
                        > .ci-artifacts/frontend-node-test.log 2>&1 || rc=$?
                    cat .ci-artifacts/frontend-node-test.log
                    test "$rc" -eq 0
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e HOME=/tmp \
                        -e NPM_CONFIG_REGISTRY \
                        -v "$HOST_WORKSPACE/frontend:/app" -w /app \
                        node:20-slim \
                        sh -lc 'npm ci --cache /tmp/npm-cache && npx svelte-kit sync && ls -la .svelte-kit/tsconfig.json && npx svelte-check --tsconfig ./tsconfig.json --output machine' \
                        > .ci-artifacts/frontend-check.log || test "$?" -eq 1
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
                        -v "$HOST_WORKSPACE:/workspace" -w /workspace \
                        "$PYTHON_IMAGE" \
                        python tools/verify_frontend_baseline.py .ci-artifacts/frontend-check.log
                    docker run --rm \
                        --user "$(id -u):$(id -g)" \
                        -e HOME=/tmp \
                        -e NPM_CONFIG_REGISTRY \
                        -v "$HOST_WORKSPACE/frontend:/app" -w /app \
                        node:20-slim \
                        sh -lc 'npm run build && grep -rq "Скачать PNG" build/_app/immutable && grep -rq mindmap.png build/_app/immutable || { echo "FATAL: mindmap export UI missing from built bundle (see tests/test_frontend_export_guard.py)"; exit 1; }' \
                        | tee .ci-artifacts/frontend-build.log
                '''
            }
        }

        stage('Production Docker build') {
            steps {
                sh '''
                    NOCACHE_FLAG="$(cat .ci-artifacts/nocache-flag)"
                    docker build $NOCACHE_FLAG --build-arg PIP_INDEX_URL --build-arg PIP_TRUSTED_HOST -t "$APP_IMAGE" .
                '''
            }
        }

        stage('GPU and model tests') {
            when {
                beforeAgent true
                expression { params.RUN_MODEL_TESTS }
            }
            agent { label 'gpu && model-tests' }
            steps {
                deleteDir()
                sh '''
                    set -eu
                    git clone --no-tags "$GIT_URL" .
                    git checkout --detach "$GIT_REF"
                '''
                withCredentials([string(credentialsId: 'dialogscribe-hf-token', variable: 'HF_TOKEN')]) {
                    sh '''
                        docker run --rm --gpus all \
                            -e HF_TOKEN \
                            -v "$WORKSPACE:/workspace" -w /workspace \
                            python:3.10-slim \
                            sh -lc 'pip install --no-cache-dir -r requirements.txt -r requirements.dev.txt >/dev/null && python -m pytest -q -m "requires_gpu or requires_hf_token or requires_model"'
                    '''
                }
            }
        }
    }

    post {
        always {
            archiveArtifacts allowEmptyArchive: true, artifacts: '.ci-artifacts/**/*', fingerprint: true
            sh 'docker image rm -f "$PYTHON_IMAGE" "$APP_IMAGE" >/dev/null 2>&1 || true'
            deleteDir()
        }
    }
}
