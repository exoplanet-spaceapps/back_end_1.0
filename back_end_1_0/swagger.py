"""
OpenAPI/Swagger documentation for the API.
"""

from flask import Flask
from flask_swagger_ui import get_swaggerui_blueprint


def get_openapi_spec() -> dict:
    """
    Generate OpenAPI specification for the API.

    Returns:
        OpenAPI specification as dictionary
    """
    return {
        "openapi": "3.0.0",
        "info": {
            "title": "Exoplanet Prediction API",
            "version": "1.0.0",
            "description": "Production-ready Flask API for serving machine learning models to predict exoplanet characteristics",
            "contact": {
                "name": "API Support",
                "email": "support@example.com"
            },
            "license": {
                "name": "MIT",
                "url": "https://opensource.org/licenses/MIT"
            }
        },
        "servers": [
            {
                "url": "http://localhost:5000",
                "description": "Development server"
            },
            {
                "url": "https://api.exoplanet.example.com",
                "description": "Production server"
            }
        ],
        "paths": {
            "/health": {
                "get": {
                    "summary": "Health Check",
                    "description": "Check API health status and available models",
                    "tags": ["System"],
                    "responses": {
                        "200": {
                            "description": "Service is healthy",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/HealthResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/info": {
                "get": {
                    "summary": "Service Information",
                    "description": "Get service capabilities and configuration",
                    "tags": ["System"],
                    "responses": {
                        "200": {
                            "description": "Service information",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/InfoResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/metrics": {
                "get": {
                    "summary": "Performance Metrics",
                    "description": "Get performance metrics and cache statistics",
                    "tags": ["System"],
                    "responses": {
                        "200": {
                            "description": "Performance metrics",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/MetricsResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/validate": {
                "post": {
                    "summary": "Validate Data",
                    "description": "Validate uploaded data without making predictions",
                    "tags": ["Data"],
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "$ref": "#/components/schemas/FileUpload"
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Validation successful",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/ValidationResponse"
                                    }
                                }
                            }
                        },
                        "400": {
                            "description": "Validation failed",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/ErrorResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/predict/rf": {
                "post": {
                    "summary": "Random Forest Prediction",
                    "description": "Get predictions using Random Forest model",
                    "tags": ["Predictions"],
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "$ref": "#/components/schemas/PredictionRequest"
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Prediction successful",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/PredictionResponse"
                                    }
                                }
                            }
                        },
                        "400": {
                            "description": "Bad request",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/ErrorResponse"
                                    }
                                }
                            }
                        },
                        "500": {
                            "description": "Internal server error",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/ErrorResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/predict/xgb": {
                "post": {
                    "summary": "XGBoost Prediction",
                    "description": "Get predictions using XGBoost model",
                    "tags": ["Predictions"],
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "$ref": "#/components/schemas/PredictionRequest"
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Prediction successful",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/PredictionResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/predict/nn": {
                "post": {
                    "summary": "Neural Network Prediction",
                    "description": "Get predictions using PyTorch Neural Network",
                    "tags": ["Predictions"],
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "$ref": "#/components/schemas/NNPredictionRequest"
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Prediction successful",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/PredictionResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/predict/ensemble": {
                "post": {
                    "summary": "Ensemble Prediction",
                    "description": "Get predictions using ensemble of models",
                    "tags": ["Predictions"],
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "$ref": "#/components/schemas/EnsembleRequest"
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Prediction successful",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/EnsemblePredictionResponse"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/batch": {
                "post": {
                    "summary": "Batch Processing",
                    "description": "Process multiple files in a single request",
                    "tags": ["Batch"],
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "files": {
                                            "type": "array",
                                            "items": {
                                                "type": "string",
                                                "format": "binary"
                                            },
                                            "description": "Multiple CSV files to process"
                                        },
                                        "model": {
                                            "type": "string",
                                            "enum": ["rf", "xgb", "nn", "ensemble"],
                                            "default": "ensemble",
                                            "description": "Model type to use"
                                        }
                                    }
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Batch processing successful",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "results": {
                                                "type": "array",
                                                "items": {
                                                    "$ref": "#/components/schemas/PredictionResponse"
                                                }
                                            },
                                            "summary": {
                                                "type": "object",
                                                "properties": {
                                                    "total_files": {"type": "integer"},
                                                    "successful": {"type": "integer"},
                                                    "failed": {"type": "integer"}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        "components": {
            "schemas": {
                "HealthResponse": {
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["healthy", "degraded", "unhealthy"]
                        },
                        "timestamp": {
                            "type": "string",
                            "format": "date-time"
                        },
                        "models": {
                            "type": "object",
                            "properties": {
                                "rf": {"type": "boolean"},
                                "xgb": {"type": "boolean"},
                                "nn": {"type": "boolean"}
                            }
                        },
                        "version": {"type": "string"}
                    }
                },
                "InfoResponse": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "version": {"type": "string"},
                        "description": {"type": "string"},
                        "capabilities": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "models": {
                            "type": "object",
                            "additionalProperties": {
                                "type": "object",
                                "properties": {
                                    "enabled": {"type": "boolean"},
                                    "version": {"type": "string"},
                                    "type": {"type": "string"}
                                }
                            }
                        }
                    }
                },
                "MetricsResponse": {
                    "type": "object",
                    "properties": {
                        "cache": {
                            "type": "object",
                            "properties": {
                                "model_cache": {
                                    "type": "object",
                                    "properties": {
                                        "size": {"type": "integer"},
                                        "max_size": {"type": "integer"},
                                        "total_hits": {"type": "integer"}
                                    }
                                },
                                "prediction_cache": {
                                    "type": "object",
                                    "properties": {
                                        "size": {"type": "integer"},
                                        "max_size": {"type": "integer"}
                                    }
                                }
                            }
                        },
                        "requests": {
                            "type": "object",
                            "properties": {
                                "total": {"type": "integer"},
                                "success": {"type": "integer"},
                                "failed": {"type": "integer"}
                            }
                        }
                    }
                },
                "ValidationResponse": {
                    "type": "object",
                    "properties": {
                        "valid": {"type": "boolean"},
                        "n_samples": {"type": "integer"},
                        "n_features": {"type": "integer"},
                        "columns": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "warnings": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    }
                },
                "FileUpload": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "CSV or ZIP file to upload"
                        },
                        "is_zip": {
                            "type": "boolean",
                            "default": false,
                            "description": "Whether the file is a ZIP archive"
                        }
                    }
                },
                "PredictionRequest": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "CSV file with features"
                        },
                        "model_path": {
                            "type": "string",
                            "description": "Path to model file (optional, uses config)"
                        },
                        "aligner_path": {
                            "type": "string",
                            "description": "Path to feature aligner (optional)"
                        },
                        "label_col": {
                            "type": "string",
                            "description": "Name of label column for metrics (optional)"
                        },
                        "threshold": {
                            "type": "number",
                            "default": 0.5,
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Classification threshold"
                        }
                    }
                },
                "NNPredictionRequest": {
                    "allOf": [
                        {"$ref": "#/components/schemas/PredictionRequest"},
                        {
                            "type": "object",
                            "properties": {
                                "batch_size": {
                                    "type": "integer",
                                    "default": 1024,
                                    "minimum": 1,
                                    "description": "Batch size for inference"
                                }
                            }
                        }
                    ]
                },
                "EnsembleRequest": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "CSV file with features"
                        },
                        "models": {
                            "type": "string",
                            "default": "rf,xgb,nn",
                            "description": "Comma-separated model names"
                        },
                        "weights": {
                            "type": "string",
                            "description": "Comma-separated weights (optional)"
                        },
                        "voting": {
                            "type": "string",
                            "enum": ["soft", "hard"],
                            "default": "soft",
                            "description": "Voting strategy"
                        },
                        "label_col": {
                            "type": "string",
                            "description": "Name of label column (optional)"
                        }
                    }
                },
                "PredictionResponse": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string"},
                        "predictions": {
                            "type": "array",
                            "items": {"type": "integer"}
                        },
                        "probabilities": {
                            "type": "array",
                            "items": {"type": "number"}
                        },
                        "threshold": {"type": "number"},
                        "n_samples": {"type": "integer"},
                        "n_features": {"type": "integer"},
                        "metrics": {
                            "type": "object",
                            "properties": {
                                "accuracy": {"type": "number"},
                                "precision": {"type": "number"},
                                "recall": {"type": "number"},
                                "f1": {"type": "number"}
                            }
                        }
                    }
                },
                "EnsemblePredictionResponse": {
                    "allOf": [
                        {"$ref": "#/components/schemas/PredictionResponse"},
                        {
                            "type": "object",
                            "properties": {
                                "individual_predictions": {
                                    "type": "object",
                                    "additionalProperties": {
                                        "$ref": "#/components/schemas/PredictionResponse"
                                    }
                                }
                            }
                        }
                    ]
                },
                "ErrorResponse": {
                    "type": "object",
                    "properties": {
                        "error": {"type": "string"},
                        "type": {"type": "string"},
                        "details": {"type": "string"}
                    }
                }
            }
        },
        "tags": [
            {
                "name": "System",
                "description": "System health and information endpoints"
            },
            {
                "name": "Data",
                "description": "Data validation and preprocessing endpoints"
            },
            {
                "name": "Predictions",
                "description": "Machine learning prediction endpoints"
            },
            {
                "name": "Batch",
                "description": "Batch processing endpoints"
            }
        ]
    }


def setup_swagger(app: Flask) -> None:
    """
    Set up Swagger UI for the Flask app.

    Args:
        app: Flask application instance
    """
    # Swagger UI configuration
    SWAGGER_URL = '/api/docs'
    API_URL = '/api/openapi.json'

    swaggerui_blueprint = get_swaggerui_blueprint(
        SWAGGER_URL,
        API_URL,
        config={
            'app_name': "Exoplanet Prediction API",
            'defaultModelsExpandDepth': -1,
            'defaultModelExpandDepth': 1,
            'docExpansion': 'list',
            'filter': True,
            'showExtensions': True,
            'showCommonExtensions': True,
            'supportedSubmitMethods': ['get', 'post', 'put', 'delete', 'patch'],
            'validatorUrl': None,
            'tryItOutEnabled': True
        }
    )

    # Register blueprint
    app.register_blueprint(swaggerui_blueprint, url_prefix=SWAGGER_URL)

    # Add route for OpenAPI spec
    @app.route('/api/openapi.json')
    def openapi_spec():
        return get_openapi_spec()

    # Add route for Redoc documentation
    @app.route('/api/redoc')
    def redoc():
        return f'''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Exoplanet API - ReDoc</title>
            <meta charset="utf-8"/>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <link href="https://fonts.googleapis.com/css?family=Montserrat:300,400,700|Roboto:300,400,700" rel="stylesheet">
        </head>
        <body>
            <redoc spec-url="{API_URL}"></redoc>
            <script src="https://cdn.jsdelivr.net/npm/redoc@latest/bundles/redoc.standalone.js"></script>
        </body>
        </html>
        '''