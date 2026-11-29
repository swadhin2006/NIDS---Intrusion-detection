from __future__ import annotations

import argparse
import json
import ipaddress
import threading
from pathlib import Path
from flask import session, redirect, url_for

import joblib
import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit

try:
    import geoip2.database
except ImportError:
    geoip2 = None


def create_app(model_path: Path, data_path: Path | None = None) -> tuple[Flask, SocketIO]:
    app = Flask(__name__)
    app.secret_key = "intrusion-guard-local-demo"
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
    bundle = joblib.load(model_path)
    all_features = bundle.get("all_features", list(bundle["selector"].feature_names_in_))
    selected_features = bundle["features"]
    data_path = data_path or Path("cicids2017_binary_balanced.csv")
    source_ip_fields = ("Source IP", "Src IP", "source_ip", "src_ip")
    geo_reader = None
    geo_database = model_path.parent / "GeoLite2-City.mmdb"
    if geoip2 is not None and geo_database.exists():
        geo_reader = geoip2.database.Reader(str(geo_database))
    metrics_path = model_path.parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    frame: pd.DataFrame | None = None
    frame_lock = threading.Lock()
    stream_stop = threading.Event()
    geo_cache: dict[str, dict] = {}
    demo_users = {"demo": "demo"}

    def load_frame() -> pd.DataFrame:
        nonlocal frame
        with frame_lock:
            if frame is None:
                frame = pd.read_csv(data_path, low_memory=False).replace([np.inf, -np.inf], np.nan).fillna(0)
            return frame

    def geo_point(index: int, attack: bool, source_ip: str | None = None) -> dict:
        if geo_reader and source_ip:
            try:
                address = ipaddress.ip_address(source_ip)
                if address.is_global:
                    city = geo_reader.city(source_ip)
                    if city.location.latitude is not None and city.location.longitude is not None:
                        return {"latitude": city.location.latitude, "longitude": city.location.longitude, "kind": "attack" if attack else "normal", "source": "MaxMind GeoLite2", "ip": source_ip, "city": city.city.name, "country": city.country.name}
            except (ValueError, geoip2.errors.AddressNotFoundError):
                pass
        if source_ip:
            try:
                address = ipaddress.ip_address(source_ip)
                if address.is_global:
                    if source_ip not in geo_cache:
                        response = requests.get(f"http://ip-api.com/json/{source_ip}?fields=status,country,city,lat,lon", timeout=1.5)
                        data = response.json()
                        if data.get("status") == "success":
                            geo_cache[source_ip] = data
                    data = geo_cache.get(source_ip)
                    if data:
                        return {"latitude": data["lat"], "longitude": data["lon"], "kind": "attack" if attack else "normal", "source": "ip-api.com", "ip": source_ip, "city": data.get("city"), "country": data.get("country")}
            except (ValueError, requests.RequestException, ValueError):
                pass
        # The supplied CSV has no source-IP field, so these coordinates are visual proxies, not geolocation.
        return {
            "latitude": round(((index * 37) % 130) - 65, 3),
            "longitude": round(((index * 71) % 340) - 170, 3),
            "kind": "attack" if attack else "normal",
            "source": "dataset-proxy",
        }

    def predict_row(values: dict, threshold: float) -> dict:
        row = pd.DataFrame([[values.get(name, 0) for name in all_features]], columns=all_features)
        row = row.apply(pd.to_numeric, errors="coerce").fillna(0)
        selected = bundle["selector"].transform(row)
        scaled = bundle["scaler"].transform(selected)
        rf_probability = float(bundle["random_forest"].predict_proba(selected)[0, 1])
        anomaly_score = float(np.clip(-bundle["isolation_forest"].score_samples(scaled)[0], 0, 1))
        anomaly = bool(bundle["isolation_forest"].predict(scaled)[0] == -1)
        supervised_attack = rf_probability >= threshold
        attack = supervised_attack or anomaly
        importances = bundle["random_forest"].feature_importances_
        ranked = sorted(zip(selected_features, importances), key=lambda item: item[1], reverse=True)[:5]
        source_ip = next((str(values[field]) for field in source_ip_fields if field in values and values[field]), None)
        return {
            "prediction": "attack" if attack else "normal",
            "attack": attack,
            "random_forest_probability": rf_probability,
            "isolation_forest_score": anomaly_score,
            "isolation_forest_anomaly": anomaly,
            "threshold": threshold,
            "reasons": ["Random Forest threshold exceeded"] if supervised_attack else [],
            "reasons": (["Random Forest threshold exceeded"] if supervised_attack else [])
            + (["Isolation Forest anomaly"] if anomaly else []),
            "top_features": [{"name": name, "importance": float(value)} for name, value in ranked],
            "source_ip": source_ip,
        }

    @app.get("/")
    def home():
        return render_template("dashboard.html")

    @app.get("/analysis")
    def analysis():
        return render_template("analysis.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if demo_users.get(username) == password:
                session["username"] = username
                return redirect(url_for("home"))
            return render_template("login.html", error="Invalid demo credentials")
        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if username and password:
                demo_users[username] = password
                session["username"] = username
                return redirect(url_for("home"))
            return render_template("register.html", error="Username and password are required")
        return render_template("register.html")

    @app.get("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "features": selected_features})

    @app.get("/api/config")
    def config():
        importances = bundle["random_forest"].feature_importances_
        ranked = sorted(zip(selected_features, importances), key=lambda item: item[1], reverse=True)
        return jsonify(
            {
                "status": "ok",
                "data_file": data_path.name,
                "total_rows": int(metrics.get("rows", 0)),
                "features": selected_features,
                "defaults": {"threshold": 0.38, "speed": 8},
                "metrics": {
                    "accuracy": metrics.get("hybrid", {}).get("accuracy", 0),
                    "precision": metrics.get("hybrid", {}).get("precision", 0),
                    "recall": metrics.get("hybrid", {}).get("recall", 0),
                    "f1": metrics.get("hybrid", {}).get("f1", 0),
                    "roc_auc": metrics.get("hybrid", {}).get("roc_auc", 0),
                    "confusion_matrix": metrics.get("hybrid_confusion_matrix", []),
                },
                "feature_importance": [{"name": name, "value": float(value)} for name, value in ranked],
                "geoip_available": True,
                "source_ip_in_dataset": any(field in all_features for field in source_ip_fields),
                "geoip_database": geo_database.name if geo_reader else None,
                "geoip_provider": "MaxMind GeoLite2 or ip-api.com live fallback",
            }
        )

    @app.get("/api/flow/<int:index>")
    def flow(index: int):
        values = load_frame().iloc[index].to_dict()
        threshold = float(request.args.get("threshold", 0.38))
        result = predict_row(values, threshold)
        result.update({"index": index, "actual": int(values.get("Attack_Binary", 0)), "geo": geo_point(index, result["attack"])})
        return jsonify(result)

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON object with feature names and values"}), 400
        missing = [name for name in all_features if name not in payload]
        if missing:
            return jsonify({"error": "Missing features", "features": missing}), 400
        result = predict_row(payload, float(payload.get("threshold", 0.5)))
        result["geo"] = geo_point(-1, result["attack"], result.get("source_ip"))
        result["index"] = -1
        result["actual"] = None
        socketio.emit("flow", result)
        return jsonify(result)

    @socketio.on("connect")
    def connected():
        emit("ready", {"status": "connected", "total_rows": int(metrics.get("rows", 0))})

    @socketio.on("stop_stream")
    def stop_stream():
        stream_stop.set()
        emit("stream_status", {"status": "stopped"})

    @socketio.on("start_stream")
    def start_stream(options=None):
        options = options or {}
        start = max(0, int(options.get("start", 0)))
        limit = max(1, min(5000, int(options.get("limit", 300))))
        speed = max(1, min(60, float(options.get("speed", 8))))
        threshold = max(0.01, min(0.99, float(options.get("threshold", 0.38))))
        stream_stop.set()
        stream_stop.clear()

        def stream_rows():
            data = load_frame()
            end = min(len(data), start + limit)
            socketio.emit("stream_status", {"status": "running", "start": start, "end": end})
            for index in range(start, end):
                if stream_stop.is_set():
                    break
                values = data.iloc[index].to_dict()
                result = predict_row(values, threshold)
                result.update({"index": index, "actual": int(values.get("Attack_Binary", 0)), "geo": geo_point(index, result["attack"])})
                socketio.emit("flow", result)
                socketio.sleep(1 / speed)
            socketio.emit("stream_status", {"status": "complete"})

        socketio.start_background_task(stream_rows)

    return app, socketio


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="artifacts/hybrid_ids.joblib", type=Path)
    parser.add_argument("--data", default="cicids2017_binary_balanced.csv", type=Path)
    parser.add_argument("--port", default=5000, type=int)
    args = parser.parse_args()
    application, socketio = create_app(args.model, args.data)
    socketio.run(application, host="127.0.0.1", port=args.port, debug=False, allow_unsafe_werkzeug=True)