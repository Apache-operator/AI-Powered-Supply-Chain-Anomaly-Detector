# Supply Chain Delay Predictor

An AI-powered system that predicts supply chain disruptions and delays by analyzing SAP data, weather patterns, news sentiment, and shipping logistics. Uses machine learning models (XGBoost, Prophet, TensorFlow) to forecast delays and provide root cause analysis via LLM-based insights.

## Features

- **Delay Prediction**: ML models trained on historical SAP and external data to forecast order delays
- **Root Cause Analysis**: LLM-powered analysis of disruption drivers (weather, news, logistics issues)
- **Feature Engineering**: Automated feature extraction from weather, news APIs, and shipping data
- **Real-time Pipeline**: Scheduled job runs that refresh predictions and trigger alerts
- **REST API**: FastAPI backend for predictions and model management
- **Dashboard**: React-based UI for monitoring predictions, viewing alerts, and exploring results
- **Alerting**: Slack and email notifications for critical delays

## Tech Stack

**Backend:**
- Python 3.x with FastAPI
- Machine Learning: scikit-learn, XGBoost, TensorFlow, Prophet
- Data: pandas, numpy, PyArrow
- SAP Connectivity: pyrfc
- Orchestration: APScheduler
- LLM: Anthropic API for root cause analysis

**Frontend:**
- React 18 with Vite
- Recharts for visualization
- Tailwind CSS for styling
- Axios for API calls

## Setup

### Prerequisites
- Python 3.10+
- Node.js 18+
- SAP system credentials (if using SAP connectivity)
- API keys for external services (Weather, News, Shipping, Anthropic)

### Backend Setup

1. Clone and navigate to the project:
   ```bash
   git clone <repo-url>
   cd <project-dir>
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables:
   ```bash
   cp .env.example .env
   # Edit .env with your SAP credentials and API keys
   ```

5. Download/retrain models (if needed):
   ```bash
   python delay_predictor.py  # Initializes models
   ```

6. Run the API server:
   ```bash
   python api.py
   # Server runs on http://localhost:8000
   # Docs available at http://localhost:8000/docs
   ```

### Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Configure environment (optional):
   ```bash
   cp .env.example .env
   # Update API_BASE_URL if running backend on a different host
   ```

4. Start dev server:
   ```bash
   npm run dev
   # Dashboard runs on http://localhost:5173
   ```

## Running Tests

```bash
# Run all Python tests
pytest

# Run specific test file
pytest test_delay_predictor.py -v

# Run with coverage
pytest --cov
```

## Key Modules

- **api.py**: FastAPI application with REST endpoints for predictions and model management
- **delay_predictor.py**: Core ML model training and inference
- **feature_engineer.py**: Feature extraction from SAP, weather, news, and logistics data
- **root_cause_analyzer.py**: LLM-powered analysis of prediction drivers
- **sap_client.py**: SAP system integration (RFC/OData)
- **weather_client.py**: Weather API integration
- **news_client.py**: News sentiment analysis
- **shipping_client.py**: Shipping/logistics data retrieval
- **config.py**: Centralized configuration management

## Configuration

Key settings in `.env`:

- **SAP_HOST, SAP_USER, SAP_PASSWORD**: SAP system credentials
- **WEATHER_API_KEY, NEWS_API_KEY, etc.**: External API credentials
- **MODEL_DIR, DATA_DIR, LOG_DIR**: Local paths for artifacts
- **RETRAIN_INTERVAL_DAYS**: How often to retrain models
- **ALERT_CHANNELS**: Where to send alerts (email, Slack)
- **AVG_DISRUPTION_COST_AVOIDED_USD**: Used for ROI calculations

## Architecture

```
Backend (Python + ML)
  ├── Data Layer: SAP, APIs (weather, news, shipping)
  ├── Feature Engineering: Extract predictive features
  ├── ML Models: XGBoost, Prophet, TensorFlow
  ├── Root Cause: LLM analysis via Anthropic
  └── REST API: FastAPI with Pydantic validation

Frontend (React + Vite)
  └── Dashboard: Predictions, alerts, model performance
```

## Pipeline & Scheduling

The system runs periodic jobs via APScheduler:
- **Refresh Cycle**: Pulls new data from SAP and external APIs
- **Feature Update**: Recomputes features for active orders
- **Prediction**: Runs models on fresh data
- **Alerting**: Sends notifications for high-risk delays
- **Retraining**: Periodically retrains models on accumulated data

## Performance & ROI

The dashboard displays estimated impact:
- **Disruption Cost Avoided**: Assumes $15,000 per prevented delay
- **False Alarm Cost**: Assumes $300 per incorrect alert
- **Overall ROI**: Calculated from prediction accuracy and business metrics

## Troubleshooting

**SAP Connection Issues:**
- Verify `SAP_HOST`, `SAP_SYSNR`, `SAP_CLIENT` in `.env`
- Check firewall/network access to SAP system
- Enable SAP RFC or OData endpoint as configured

**Model Load Failures:**
- Ensure `MODEL_DIR` path exists and has read permissions
- Check that trained model files (`.pkl`, `.joblib`) are present
- Run `python delay_predictor.py` to initialize/retrain

**API Errors:**
- Check logs in `LOG_DIR`
- Verify all required API keys are set in `.env`
- Ensure backend and frontend `API_BASE_URL` align

## Contributing

Contributions are welcome. Please ensure:
- Code passes linting (`eslint` for frontend, `flake8` for backend)
- Tests pass (`pytest` for backend)
- Commit messages are descriptive

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Support

For issues or questions, please open a GitHub issue or contact the development team.
