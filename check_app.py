import json, traceback

try:
    import app
    app.initialize_engine()
    data = app.generate_api_data()
    summary = {
        'signal': data.get('metrics', {}).get('signal'),
        'initialization_error': data.get('metrics', {}).get('initialization_error'),
        'confidence': data.get('metrics', {}).get('confidence'),
        'directional_accuracy': data.get('metrics', {}).get('directional_accuracy'),
        'trade_count': data.get('metrics', {}).get('trade_count'),
        'price_target': data.get('metrics', {}).get('price_target'),
        'regression_mae': data.get('metrics', {}).get('regression_mae'),
        'regression_rmse': data.get('metrics', {}).get('regression_rmse'),
        'prediction_history_len': len(data.get('prediction_history', [])),
        'loss_history_len': len(data.get('loss_history', [])),
        'first_prediction': data.get('prediction_history', [None])[0]
    }
    print(json.dumps(summary, indent=2))
except Exception as e:
    traceback.print_exc()
    print('ERROR:', e)
