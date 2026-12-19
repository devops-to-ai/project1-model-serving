from pipeline.flows import drift_retrain_flow

if __name__ == '__main__':
    drift_retrain_flow.serve(name='nightly-drift-check', cron='0 2 * * *')
