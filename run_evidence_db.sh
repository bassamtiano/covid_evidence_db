# flask --app evidence_api run --host 0.0.0.0 --port 3000

python evidence_api.py --host 0.0.0.0 --port 3000 --test_dataset_type 'mm_covid19, recovery, mmcovar' --enable_entailment_check 'true'