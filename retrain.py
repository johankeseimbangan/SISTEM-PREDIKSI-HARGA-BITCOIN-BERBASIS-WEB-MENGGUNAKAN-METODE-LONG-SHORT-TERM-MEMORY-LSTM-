import time
import joblib
from app import prepare_training_data, get_trained_model, MODEL_PATH, SCALER_PATH, TARGET_SCALER_PATH, CLASS_HISTORY_PATH

print('Starting retrain...')
start = time.time()
prepared = prepare_training_data()
print('Data prepared. Starting model.fit...')
model, history = get_trained_model(prepared)
print('Training finished. Saving model and artifacts...')
model.save(MODEL_PATH)
joblib.dump(prepared['scaler'], SCALER_PATH)
joblib.dump(prepared['target_scaler'], TARGET_SCALER_PATH)
# history may be Keras History object
hist_dict = history.history if hasattr(history, 'history') else (history if isinstance(history, dict) else None)
if hist_dict is not None:
    joblib.dump(hist_dict, CLASS_HISTORY_PATH)
    print('Saved history with', len(hist_dict.get('loss', [])), 'epochs')
else:
    print('No history dict available to save')
end = time.time()
print('Retrain completed in', round(end - start, 2), 'seconds')
