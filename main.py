"""
FIN-DECIDE X: Main CLI Entry Point
Supports data generation, model training, running the full research experimental suite,
and serving the interactive web simulator application.
"""

import os
import sys
import argparse
import uvicorn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

def main():
    parser = argparse.ArgumentParser(description="FIN-DECIDE X: Intelligent Corporate Financial Decision Simulator")
    parser.add_argument(
        "--mode",
        choices=["data", "train", "experiment", "serve", "all"],
        default="serve",
        help="Execution mode: data, train, experiment, serve, or all"
    )
    parser.add_argument("--port", type=int, default=8000, help="Port for the FastAPI web server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind")

    args = parser.parse_args()

    if args.mode in ["data", "all"]:
        print("[1/4] Generating 10-year corporate financial time series...")
        from data.generator import FinancialDataGenerator
        gen = FinancialDataGenerator()
        df = gen.generate_monthly_series(n_months=120)
        data_path = os.path.join(BASE_DIR, "data", "monthly_financials.csv")
        df.to_csv(data_path, index=False)
        print(f"Data saved: {data_path} ({len(df)} records)")

    if args.mode in ["train", "all"]:
        print("[2/4] Training baseline and deep learning forecasting models...")
        from models.trainer import ModelTrainer
        trainer = ModelTrainer()
        trainer.train_and_evaluate_all()

    if args.mode in ["experiment", "all"]:
        print("[3/4] Running Experiments A, B, C, and D...")
        from experiments.run_experiments import ExperimentSuite
        suite = ExperimentSuite()
        suite.run_all_and_save()

    if args.mode in ["serve", "all"]:
        print(f"\n=================================================================")
        print(f"   FIN-DECIDE X: Intelligent Decision Simulator Web Application   ")
        print(f"   Tagline: Simulate decisions. Stress-test financial futures.   ")
        print(f"   URL: http://{args.host}:{args.port}                          ")
        print(f"=================================================================\n")
        from api.app import app
        uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
