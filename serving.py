"""
This example demonstrates how to specify pip requirements using `pip_requirements` and
`extra_pip_requirements` when logging a model via `mlflow.*.log_model`.
"""

import tempfile

import sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor

import mlflow
from mlflow.artifacts import download_artifacts
from mlflow.models.signature import infer_signature


def read_lines(path):
    with open(path) as f:
        return f.read().splitlines()


def get_pip_requirements(run_id, artifact_path, return_constraints=False):
    req_path = download_artifacts(run_id=run_id, artifact_path=f"{artifact_path}/requirements.txt")
    reqs = read_lines(req_path)

    if return_constraints:
        con_path = download_artifacts(
            run_id=run_id, artifact_path=f"{artifact_path}/constraints.txt"
        )
        cons = read_lines(con_path)
        return set(reqs), set(cons)

    return set(reqs)


def main():
    # CHANGED: Load California Housing dataset
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target

    # CHANGED: Train Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)
    signature = infer_signature(X, predictions)

    # CHANGED: Pip requirements for sklearn model
    sklearn_req = f"scikit-learn=={sklearn.__version__}"

    with mlflow.start_run() as run:
        run_id = run.info.run_id

        # Default: log model and infer dependencies
        artifact_path = "default"
        mlflow.sklearn.log_model(model, artifact_path, signature=signature)
        pip_reqs = get_pip_requirements(run_id, artifact_path)
        assert sklearn_req in pip_reqs, pip_reqs

        # Using `pip_requirements` override
        artifact_path = "pip_requirements"
        mlflow.sklearn.log_model(
            model, artifact_path, pip_requirements=[sklearn_req], signature=signature
        )
        pip_reqs = get_pip_requirements(run_id, artifact_path)
        assert sklearn_req in pip_reqs, pip_reqs

        # Using `extra_pip_requirements`
        artifact_path = "extra_pip_requirements"
        mlflow.sklearn.log_model(
            model, artifact_path, extra_pip_requirements=[sklearn_req], signature=signature
        )
        pip_reqs = get_pip_requirements(run_id, artifact_path)
        assert sklearn_req in pip_reqs, pip_reqs

        # Using a custom requirements file
        with tempfile.NamedTemporaryFile("w", suffix=".requirements.txt") as f:
            f.write(sklearn_req)
            f.flush()

            artifact_path = "requirements_file_path"
            mlflow.sklearn.log_model(
                model, artifact_path, pip_requirements=f.name, signature=signature
            )
            pip_reqs = get_pip_requirements(run_id, artifact_path)
            assert sklearn_req in pip_reqs, pip_reqs

            artifact_path = "requirements_file_list"
            mlflow.sklearn.log_model(
                model,
                artifact_path,
                pip_requirements=[sklearn_req, f"-r {f.name}"],
                signature=signature,
            )
            pip_reqs = get_pip_requirements(run_id, artifact_path)
            assert sklearn_req in pip_reqs, pip_reqs

        # Using a constraints file
        with tempfile.NamedTemporaryFile("w", suffix=".constraints.txt") as f:
            f.write(sklearn_req)
            f.flush()

            artifact_path = "constraints_file"
            mlflow.sklearn.log_model(
                model,
                artifact_path,
                pip_requirements=[sklearn_req, f"-c {f.name}"],
                signature=signature,
            )

            pip_reqs, pip_cons = get_pip_requirements(
                run_id, artifact_path, return_constraints=True
            )
            assert sklearn_req in pip_reqs, pip_reqs
            assert pip_cons == {sklearn_req}, pip_cons


if __name__ == "__main__":
    main()
