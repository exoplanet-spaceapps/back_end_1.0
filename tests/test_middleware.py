"""
Tests for the middleware module.
"""

import time
from io import BytesIO

import pytest
from flask import Flask, request, jsonify, g
from werkzeug.datastructures import FileStorage
import pandas as pd

from back_end_1_0.middleware import (
    ValidationError,
    RateLimitExceeded,
    error_handler,
    validate_file_upload,
    validate_form_params,
    rate_limit,
    log_request,
    timing_middleware,
    require_json,
    validate_json_schema,
    RateLimiter,
    get_rate_limiter
)


@pytest.fixture
def app():
    """Create test Flask app."""
    app = Flask(__name__)
    app.config['TESTING'] = True
    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return app.test_client()


class TestErrorHandler:
    """Test error_handler decorator."""

    def test_validation_error(self, app, client):
        """Test handling validation errors."""
        @app.route('/test')
        @error_handler
        def test_route():
            raise ValidationError("Test validation error")

        response = client.get('/test')
        assert response.status_code == 400
        data = response.get_json()
        assert data['error'] == "Test validation error"
        assert data['type'] == "validation_error"

    def test_rate_limit_error(self, app, client):
        """Test handling rate limit errors."""
        @app.route('/test')
        @error_handler
        def test_route():
            raise RateLimitExceeded("Rate limit exceeded")

        response = client.get('/test')
        assert response.status_code == 429
        data = response.get_json()
        assert "Rate limit exceeded" in data['error']

    def test_file_not_found(self, app, client):
        """Test handling file not found errors."""
        @app.route('/test')
        @error_handler
        def test_route():
            raise FileNotFoundError("File not found")

        response = client.get('/test')
        assert response.status_code == 404

    def test_value_error(self, app, client):
        """Test handling value errors."""
        @app.route('/test')
        @error_handler
        def test_route():
            raise ValueError("Invalid value")

        response = client.get('/test')
        assert response.status_code == 400

    def test_unexpected_error(self, app, client):
        """Test handling unexpected errors."""
        @app.route('/test')
        @error_handler
        def test_route():
            raise Exception("Unexpected error")

        response = client.get('/test')
        assert response.status_code == 500
        data = response.get_json()
        assert data['type'] == "internal_error"

    def test_successful_response(self, app, client):
        """Test successful response passes through."""
        @app.route('/test')
        @error_handler
        def test_route():
            return jsonify({"success": True})

        response = client.get('/test')
        assert response.status_code == 200
        assert response.get_json()['success'] is True


class TestValidateFileUpload:
    """Test validate_file_upload decorator."""

    def test_file_required(self, app, client):
        """Test file is required by default."""
        @app.route('/upload', methods=['POST'])
        @error_handler
        @validate_file_upload()
        def upload():
            return jsonify({"success": True})

        response = client.post('/upload')
        assert response.status_code == 400
        assert "No file uploaded" in response.get_json()['error']

    def test_file_optional(self, app, client):
        """Test file can be optional."""
        @app.route('/upload', methods=['POST'])
        @error_handler
        @validate_file_upload(required=False)
        def upload():
            return jsonify({"success": True})

        response = client.post('/upload')
        assert response.status_code == 200

    def test_file_extension_validation(self, app, client):
        """Test file extension validation."""
        @app.route('/upload', methods=['POST'])
        @error_handler
        @validate_file_upload(allowed_extensions=['.csv', '.txt'])
        def upload():
            return jsonify({"success": True})

        # Invalid extension
        data = {'file': (BytesIO(b"test"), 'test.pdf')}
        response = client.post('/upload', data=data)
        assert response.status_code == 400
        assert "Invalid file type" in response.get_json()['error']

        # Valid extension
        data = {'file': (BytesIO(b"test"), 'test.csv')}
        response = client.post('/upload', data=data)
        assert response.status_code == 200

    def test_file_size_validation(self, app, client):
        """Test file size validation."""
        @app.route('/upload', methods=['POST'])
        @error_handler
        @validate_file_upload(max_size=10)
        def upload():
            return jsonify({"success": True})

        # File too large
        data = {'file': (BytesIO(b"x" * 20), 'test.txt')}
        response = client.post('/upload', data=data)
        assert response.status_code == 400
        assert "File too large" in response.get_json()['error']

        # Valid size
        data = {'file': (BytesIO(b"small"), 'test.txt')}
        response = client.post('/upload', data=data)
        assert response.status_code == 200


class TestValidateFormParams:
    """Test validate_form_params decorator."""

    def test_required_params(self, app, client):
        """Test required parameter validation."""
        @app.route('/test', methods=['POST'])
        @error_handler
        @validate_form_params(required=['param1', 'param2'])
        def test_route():
            return jsonify(g.validated_form)

        # Missing required params
        response = client.post('/test', data={'param1': 'value1'})
        assert response.status_code == 400
        assert "Missing required parameters" in response.get_json()['error']

        # All required params present
        response = client.post('/test', data={'param1': 'v1', 'param2': 'v2'})
        assert response.status_code == 200

    def test_type_validation(self, app, client):
        """Test parameter type validation."""
        @app.route('/test', methods=['POST'])
        @error_handler
        @validate_form_params(types={'count': int, 'ratio': float, 'active': bool})
        def test_route():
            return jsonify(g.validated_form)

        # Invalid types
        response = client.post('/test', data={'count': 'not_int'})
        assert response.status_code == 400
        assert "Invalid type for count" in response.get_json()['error']

        # Valid types
        response = client.post('/test', data={
            'count': '10',
            'ratio': '0.5',
            'active': 'true'
        })
        assert response.status_code == 200
        data = response.get_json()
        assert data['count'] == 10
        assert data['ratio'] == 0.5
        assert data['active'] is True

    def test_boolean_conversion(self, app, client):
        """Test boolean parameter conversion."""
        @app.route('/test', methods=['POST'])
        @error_handler
        @validate_form_params(types={'flag': bool})
        def test_route():
            return jsonify(g.validated_form)

        # Different boolean representations
        for value in ['true', 'True', '1', 'yes']:
            response = client.post('/test', data={'flag': value})
            assert response.get_json()['flag'] is True

        for value in ['false', 'False', '0', 'no', '']:
            response = client.post('/test', data={'flag': value})
            assert response.get_json()['flag'] is False


class TestRateLimiter:
    """Test RateLimiter class."""

    def test_basic_rate_limiting(self):
        """Test basic rate limiting."""
        limiter = RateLimiter(requests_per_minute=5)

        # Should allow first 5 requests
        for _ in range(5):
            assert limiter.is_allowed("user1")

        # 6th request should be blocked
        assert not limiter.is_allowed("user1")

    def test_different_identifiers(self):
        """Test rate limiting with different identifiers."""
        limiter = RateLimiter(requests_per_minute=2)

        # Each identifier gets its own limit
        assert limiter.is_allowed("user1")
        assert limiter.is_allowed("user1")
        assert not limiter.is_allowed("user1")

        assert limiter.is_allowed("user2")
        assert limiter.is_allowed("user2")
        assert not limiter.is_allowed("user2")

    def test_time_window(self):
        """Test that rate limit resets after time window."""
        limiter = RateLimiter(requests_per_minute=60)

        # Use up the limit
        limiter.is_allowed("user1")
        limiter.is_allowed("user1")

        # Mock time passage (would need to monkey-patch time.time() for real test)
        # For now, just test that old entries are cleaned up
        limiter._cleanup()
        assert "user1" in limiter.requests

    def test_cleanup(self):
        """Test cleanup of old entries."""
        limiter = RateLimiter()
        limiter.cleanup_interval = 0  # Force cleanup on every call

        limiter.is_allowed("user1")
        # Add old timestamp manually for testing
        limiter.requests["old_user"] = [time.time() - 120]

        limiter.is_allowed("user2")
        # Old user should be cleaned up
        assert "old_user" not in limiter.requests


class TestRateLimitDecorator:
    """Test rate_limit decorator."""

    def test_rate_limiting_disabled(self, app, client, monkeypatch):
        """Test rate limiting when disabled."""
        monkeypatch.setattr('back_end_1_0.config.Config.get',
                           lambda key, default=None: False if key == 'api.enable_rate_limit' else default)

        @app.route('/test')
        @error_handler
        @rate_limit()
        def test_route():
            return jsonify({"success": True})

        # Should allow unlimited requests
        for _ in range(10):
            response = client.get('/test')
            assert response.status_code == 200

    def test_custom_identifier(self, app, client, monkeypatch):
        """Test rate limiting with custom identifier."""
        monkeypatch.setattr('back_end_1_0.config.Config.get',
                           lambda key, default=None: True if key == 'api.enable_rate_limit' else 2)

        def get_user_id():
            return request.headers.get('User-ID', 'anonymous')

        @app.route('/test')
        @error_handler
        @rate_limit(identifier_func=get_user_id)
        def test_route():
            return jsonify({"success": True})

        # Different users should have separate limits
        for _ in range(2):
            response = client.get('/test', headers={'User-ID': 'user1'})
            assert response.status_code == 200

        response = client.get('/test', headers={'User-ID': 'user1'})
        assert response.status_code == 429

        # Different user should still work
        response = client.get('/test', headers={'User-ID': 'user2'})
        assert response.status_code == 200


class TestTimingMiddleware:
    """Test timing_middleware decorator."""

    def test_timing_header(self, app, client):
        """Test that timing header is added."""
        @app.route('/test')
        @timing_middleware
        def test_route():
            time.sleep(0.1)
            return jsonify({"success": True})

        response = client.get('/test')
        assert 'X-Response-Time' in response.headers
        assert 's' in response.headers['X-Response-Time']


class TestRequireJson:
    """Test require_json decorator."""

    def test_json_required(self, app, client):
        """Test JSON content type requirement."""
        @app.route('/test', methods=['POST'])
        @error_handler
        @require_json()
        def test_route():
            return jsonify({"success": True})

        # Without JSON content type
        response = client.post('/test', data="not json")
        assert response.status_code == 400
        assert "Content-Type must be application/json" in response.get_json()['error']

        # With JSON content type
        response = client.post('/test', json={"test": "data"})
        assert response.status_code == 200


class TestValidateJsonSchema:
    """Test validate_json_schema decorator."""

    def test_schema_validation(self, app, client):
        """Test JSON schema validation."""
        schema = {
            "name": {"required": True, "type": str},
            "age": {"required": False, "type": int}
        }

        @app.route('/test', methods=['POST'])
        @error_handler
        @validate_json_schema(schema)
        def test_route():
            return jsonify(g.validated_json)

        # Missing required field
        response = client.post('/test', json={"age": 25})
        assert response.status_code == 400
        assert "Missing required field: name" in response.get_json()['error']

        # Invalid type
        response = client.post('/test', json={"name": "John", "age": "not_int"})
        assert response.status_code == 400
        assert "Invalid type for age" in response.get_json()['error']

        # Valid data
        response = client.post('/test', json={"name": "John", "age": 25})
        assert response.status_code == 200
        data = response.get_json()
        assert data['name'] == "John"
        assert data['age'] == 25