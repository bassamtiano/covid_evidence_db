export FLASK_RUN_HOST="0.0.0.0"
export FLASK_RUN_PORT="3000"
export TEST_DATASET_TYPE="mm_covid19, recovery, mmcovar"
export ENABLE_ENTAILMENT_CHECK="true"
export EVENTLET_NO_GREENDNS=yes

gunicorn -w 6 --threads 6 -k gthread -b 0.0.0.0:3000 'evidence_api:run_api_server()'