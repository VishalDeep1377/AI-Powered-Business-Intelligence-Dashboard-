# Architecture Documentation

## Overview

The AI-Powered Business Intelligence Dashboard is a comprehensive, production-ready system designed to provide real-time insights, predictive analytics, and automated anomaly detection for business data. The system is built with a modular, scalable architecture that supports multiple data sources, forecasting models, and deployment options.

## System Architecture

```mermaid
graph TB
    A[Data Sources] --> B[Data Ingestion Layer]
    B --> C[Data Processing Layer]
    C --> D[Feature Engineering]
    D --> E[Model Training Layer]
    E --> F[Forecasting Models]
    E --> G[Anomaly Detection]
    F --> H[Streamlit Dashboard]
    G --> H
    H --> I[Interactive Visualizations]
    H --> J[Automated Insights]
    H --> K[Export/Reports]
    
    L[Configuration] --> A
    L --> B
    L --> E
    L --> H
    
    M[Logging] --> A
    M --> B
    M --> E
    M --> H
    
    N[API Simulator] --> B
    O[Model Persistence] --> E
    P[Evaluation Metrics] --> E
```

## Component Overview

### 1. Data Layer

#### Data Sources
- **CSV Files**: Static data import from CSV files
- **Simulated API**: Real-time data streaming for demo purposes
- **Database**: Support for external database connections (extensible)

#### Data Ingestion (`src/data/`)
- **`generator.py`**: Synthetic data generation with realistic patterns
- **`ingestion.py`**: Data loading from various sources
- **`loader.py`**: Optimized data loading with caching

### 2. Processing Layer

#### Data Preprocessing (`src/preprocessing/`)
- **`clean.py`**: Data cleaning and validation
- **`features.py`**: Feature engineering for time series and business metrics

#### Feature Engineering
- Time-based features (seasonality, trends, holidays)
- Lag features for time series forecasting
- Rolling window statistics
- Business-specific metrics (AOV, customer segments)
- Interaction features between variables

### 3. Modeling Layer

#### Forecasting Models (`src/models/forecast.py`)
- **Prophet**: Facebook's time series forecasting tool
- **SARIMAX**: Statistical time series model
- **LSTM**: Deep learning approach for complex patterns

#### Anomaly Detection (`src/models/anomaly.py`)
- **Isolation Forest**: Unsupervised anomaly detection
- **Z-Score**: Statistical anomaly detection
- **Hybrid**: Combination of multiple methods
- **Time Series**: Specialized for temporal data

#### Model Management
- **`train.py`**: Model training pipeline
- **`evaluate.py`**: Model evaluation and metrics
- **`persistence.py`**: Model saving and loading

### 4. Application Layer

#### Streamlit Dashboard (`src/app/`)
- **`streamlit_app.py`**: Main dashboard application
- **`components.py`**: Reusable UI components

#### API Simulator (`src/api/`)
- **`simulate_api.py`**: Real-time data streaming API

#### Visualization (`src/viz/`)
- **`plots.py`**: Interactive Plotly visualizations

### 5. Utilities

#### Configuration (`src/config.py`)
- Centralized configuration management
- Environment variable support
- YAML-based configuration

#### Logging (`src/utils/logger.py`)
- Structured logging with rotation
- Multiple log levels and handlers

#### Insights (`src/utils/`)
- **`insights.py`**: Template-based insights generation
- **`openai_insights.py`**: AI-powered insights (optional)

## Data Flow

### 1. Data Ingestion Flow
```
Data Source → DataIngestion → DataLoader → Cached Data
```

### 2. Processing Flow
```
Raw Data → DataCleaner → FeatureEngineer → Processed Data
```

### 3. Modeling Flow
```
Processed Data → ModelTrainer → Trained Models → Predictions
```

### 4. Dashboard Flow
```
Predictions → StreamlitApp → Interactive Visualizations → User Insights
```

## Technology Stack

### Core Technologies
- **Python 3.10+**: Primary programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Streamlit**: Web application framework

### Machine Learning
- **Prophet**: Time series forecasting
- **Statsmodels**: Statistical modeling
- **Scikit-learn**: Machine learning utilities
- **TensorFlow/Keras**: Deep learning (optional)

### Visualization
- **Plotly**: Interactive visualizations
- **Matplotlib**: Static plotting
- **Seaborn**: Statistical visualization

### Data Processing
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **SciPy**: Scientific computing

### Web Framework
- **Streamlit**: Dashboard framework
- **FastAPI**: API simulator
- **Uvicorn**: ASGI server

### Deployment
- **Docker**: Containerization
- **Docker Compose**: Multi-container orchestration
- **GitHub Actions**: CI/CD pipeline

## Configuration Management

### Configuration Files
- **`config/config.yaml`**: Main configuration
- **`config/logging.yaml`**: Logging configuration
- **`.env`**: Environment variables (optional)

### Configuration Structure
```yaml
data:
  sample_csv: data/sample_sales.csv
  start_date: '2022-01-01'
  end_date: '2024-12-31'
  n_products: 200
  n_regions: 8

model:
  forecast_model: 'prophet'
  forecast_horizon_days: 30
  retrain_freq_days: 7

anomaly:
  method: 'isolation_forest'
  contamination: 0.01

app:
  cache_ttl_seconds: 3600
  max_upload_size_mb: 100
```

## Security Considerations

### Data Security
- No sensitive data in logs
- Environment variable for API keys
- Input validation and sanitization

### Application Security
- Docker container isolation
- Minimal base image
- Regular dependency updates

### API Security
- Rate limiting (configurable)
- Input validation
- Error handling without information leakage

## Performance Optimization

### Caching Strategy
- Data caching with TTL
- Model caching for repeated predictions
- Visualization caching

### Memory Management
- Efficient data structures
- Lazy loading where possible
- Memory profiling and optimization

### Scalability
- Modular architecture
- Configurable parameters
- Horizontal scaling support

## Monitoring and Logging

### Logging Levels
- **DEBUG**: Detailed information for debugging
- **INFO**: General information about program execution
- **WARNING**: Warning messages for potential issues
- **ERROR**: Error messages for failed operations

### Log Rotation
- File size-based rotation
- Time-based rotation
- Compressed log archives

### Metrics
- Model performance metrics
- Data quality metrics
- System performance metrics

## Deployment Options

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run dashboard
streamlit run src/app/streamlit_app.py

# Run API simulator
python src/api/simulate_api.py --speed 60
```

### Docker Deployment
```bash
# Build image
docker build -t ai-bi-dashboard:latest -f docker/Dockerfile .

# Run container
docker run -p 8501:8501 ai-bi-dashboard:latest

# Or use docker-compose
docker-compose up
```

### Cloud Deployment
- **Streamlit Cloud**: One-click deployment
- **AWS/GCP/Azure**: Container-based deployment
- **Kubernetes**: Orchestrated deployment

## Testing Strategy

### Unit Tests
- Individual component testing
- Mock external dependencies
- Edge case coverage

### Integration Tests
- End-to-end workflow testing
- API endpoint testing
- Data pipeline testing

### Performance Tests
- Load testing
- Memory usage testing
- Response time testing

## Maintenance and Updates

### Regular Maintenance
- Dependency updates
- Security patches
- Performance monitoring

### Model Retraining
- Automated retraining pipeline
- Model versioning
- A/B testing support

### Data Quality Monitoring
- Automated data validation
- Quality metrics tracking
- Alert system for anomalies

## Future Enhancements

### Planned Features
- Real-time data streaming
- Advanced ML models
- Custom dashboard themes
- Multi-tenant support

### Scalability Improvements
- Microservices architecture
- Message queue integration
- Distributed computing support

### Integration Options
- Database connectors
- Third-party API integrations
- Cloud service integrations
