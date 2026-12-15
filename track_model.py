import runpy
import mlflow
import mlflow.sklearn

# 1. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Delivery-Time-Prediction")

# 2. Start an experiment run
with mlflow.start_run(run_name="Linear-Regression"):

    # Execute our existing training script
    result = runpy.run_path("train_model.py")

    # 3. Record parameters
    mlflow.log_param("algorithm", "LinearRegression")
    mlflow.log_param("dataset_size", 200)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    # 4. Record evaluation metrics
    mlflow.log_metric("MAE", float(result["mae"]))
    mlflow.log_metric("RMSE", float(result["rmse"]))

    # 5. Save the trained model
    model_info = mlflow.sklearn.log_model(
        result["model"],
        name="model",
        input_example=result["X_train"][:2]
    )

# 6. Register the saved model
version = mlflow.register_model(
    model_info.model_uri,
    "DeliveryTimeModel"
)

print("Registered model:", version.name)
print("Model version:", version.version)
