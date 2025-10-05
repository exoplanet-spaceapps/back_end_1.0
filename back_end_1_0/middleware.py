"""
Middleware for request validation, error handling, and rate limiting.
"""

import functools
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

from flask import jsonify, request, g
from werkzeug.exceptions import HTTPException
from werkzeug.datastructures import FileStorage
import pandas as pd

from .logger import get_logger
from .config import Config

logger = get_logger(__name__)


class ValidationError(Exception):
    """Raised when request validation fails."""
    pass


class RateLimitExceeded(Exception):
    """Raised when rate limit is exceeded."""
    pass


def error_handler(func: Callable) -> Callable:
    """
    Decorator to handle errors in API endpoints.

    Converts exceptions to appropriate JSON responses.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ValidationError as e:
            logger.warning(f"Validation error: {e}")
            return jsonify({"error": str(e), "type": "validation_error"}), 400
        except RateLimitExceeded as e:
            logger.warning(f"Rate limit exceeded: {e}")
            return jsonify({"error": str(e), "type": "rate_limit_exceeded"}), 429
        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            return jsonify({"error": str(e), "type": "file_not_found"}), 404
        except ValueError as e:
            logger.error(f"Value error: {e}")
            return jsonify({"error": str(e), "type": "value_error"}), 400
        except HTTPException as e:
            # Let Flask handle HTTP exceptions
            raise
        except Exception as e:
            logger.exception(f"Unexpected error in {func.__name__}")
            return jsonify({
                "error": "An unexpected error occurred",
                "type": "internal_error",
                "details": str(e) if Config.get("api.debug", False) else None
            }), 500

    return wrapper


def validate_file_upload(
    allowed_extensions: Optional[List[str]] = None,
    max_size: Optional[int] = None,
    required: bool = True
) -> Callable:
    """
    Decorator to validate file uploads.

    Args:
        allowed_extensions: List of allowed file extensions (e.g., ['.csv', '.zip'])
        max_size: Maximum file size in bytes
        required: Whether file is required
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if 'file' not in request.files:
                if required:
                    raise ValidationError("No file uploaded")
                else:
                    return func(*args, **kwargs)

            file = request.files['file']

            if file.filename == '':
                if required:
                    raise ValidationError("No file selected")
                else:
                    return func(*args, **kwargs)

            # Check extension
            if allowed_extensions:
                ext = '.' + file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
                if ext not in allowed_extensions:
                    raise ValidationError(f"Invalid file type. Allowed: {', '.join(allowed_extensions)}")

            # Check file size
            if max_size:
                # Save current position
                pos = file.stream.tell()
                # Seek to end to get size
                file.stream.seek(0, 2)
                size = file.stream.tell()
                # Restore position
                file.stream.seek(pos)

                if size > max_size:
                    raise ValidationError(f"File too large. Maximum size: {max_size / (1024*1024):.1f}MB")

            return func(*args, **kwargs)

        return wrapper
    return decorator


def validate_form_params(
    required: Optional[List[str]] = None,
    optional: Optional[List[str]] = None,
    types: Optional[Dict[str, type]] = None
) -> Callable:
    """
    Decorator to validate form parameters.

    Args:
        required: List of required parameter names
        optional: List of optional parameter names
        types: Dictionary mapping parameter names to expected types
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            form_data = request.form.to_dict()

            # Check required parameters
            if required:
                missing = set(required) - set(form_data.keys())
                if missing:
                    raise ValidationError(f"Missing required parameters: {', '.join(missing)}")

            # Check for unknown parameters
            if required or optional:
                allowed = set(required or []) | set(optional or [])
                unknown = set(form_data.keys()) - allowed
                if unknown and not Config.get("api.allow_unknown_params", False):
                    logger.warning(f"Unknown parameters received: {unknown}")

            # Type validation
            if types:
                for param, expected_type in types.items():
                    if param in form_data:
                        try:
                            if expected_type == bool:
                                # Special handling for boolean
                                form_data[param] = form_data[param].lower() in ('true', '1', 'yes')
                            elif expected_type == float:
                                form_data[param] = float(form_data[param])
                            elif expected_type == int:
                                form_data[param] = int(form_data[param])
                        except (ValueError, AttributeError) as e:
                            raise ValidationError(f"Invalid type for {param}: expected {expected_type.__name__}")

            # Store validated data
            g.validated_form = form_data
            return func(*args, **kwargs)

        return wrapper
    return decorator


class RateLimiter:
    """Simple in-memory rate limiter."""

    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.requests = defaultdict(list)
        self.cleanup_interval = 300  # Cleanup old entries every 5 minutes
        self.last_cleanup = time.time()

    def _cleanup(self):
        """Remove old entries from memory."""
        now = time.time()
        if now - self.last_cleanup > self.cleanup_interval:
            cutoff = now - 60
            for ip in list(self.requests.keys()):
                self.requests[ip] = [t for t in self.requests[ip] if t > cutoff]
                if not self.requests[ip]:
                    del self.requests[ip]
            self.last_cleanup = now

    def is_allowed(self, identifier: str) -> bool:
        """Check if request is allowed."""
        self._cleanup()

        now = time.time()
        minute_ago = now - 60

        # Remove old requests
        self.requests[identifier] = [t for t in self.requests[identifier] if t > minute_ago]

        # Check limit
        if len(self.requests[identifier]) >= self.requests_per_minute:
            return False

        # Add current request
        self.requests[identifier].append(now)
        return True


# Global rate limiter instance
_rate_limiter = None


def get_rate_limiter() -> RateLimiter:
    """Get or create the global rate limiter."""
    global _rate_limiter
    if _rate_limiter is None:
        rpm = Config.get("api.rate_limit_per_minute", 60)
        _rate_limiter = RateLimiter(requests_per_minute=rpm)
    return _rate_limiter


def rate_limit(identifier_func: Optional[Callable] = None) -> Callable:
    """
    Decorator to apply rate limiting.

    Args:
        identifier_func: Function to get identifier from request (default: IP address)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not Config.get("api.enable_rate_limit", False):
                return func(*args, **kwargs)

            # Get identifier
            if identifier_func:
                identifier = identifier_func()
            else:
                identifier = request.remote_addr or "unknown"

            # Check rate limit
            limiter = get_rate_limiter()
            if not limiter.is_allowed(identifier):
                raise RateLimitExceeded(f"Rate limit exceeded. Maximum {limiter.requests_per_minute} requests per minute.")

            return func(*args, **kwargs)

        return wrapper
    return decorator


def log_request() -> Callable:
    """Decorator to log request details."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()

            logger.info(f"Request: {request.method} {request.path} from {request.remote_addr}")

            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start_time
                logger.info(f"Response: {request.path} completed in {elapsed:.3f}s")
                return result
            except Exception as e:
                elapsed = time.time() - start_time
                logger.error(f"Error: {request.path} failed after {elapsed:.3f}s - {e}")
                raise

        return wrapper
    return decorator


def require_json() -> Callable:
    """Decorator to require JSON content type."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not request.is_json:
                raise ValidationError("Content-Type must be application/json")
            return func(*args, **kwargs)

        return wrapper
    return decorator


def validate_json_schema(schema: Dict[str, Any]) -> Callable:
    """
    Decorator to validate JSON request against a schema.

    Simple schema validation - for production use jsonschema library.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not request.is_json:
                raise ValidationError("Content-Type must be application/json")

            data = request.get_json()

            # Simple validation
            for field, rules in schema.items():
                if isinstance(rules, dict):
                    required = rules.get("required", False)
                    field_type = rules.get("type", None)

                    if required and field not in data:
                        raise ValidationError(f"Missing required field: {field}")

                    if field in data and field_type:
                        if not isinstance(data[field], field_type):
                            raise ValidationError(f"Invalid type for {field}: expected {field_type.__name__}")

            g.validated_json = data
            return func(*args, **kwargs)

        return wrapper
    return decorator


def timing_middleware(func: Callable) -> Callable:
    """Decorator to add timing information to response headers."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start

        # Add timing header if result is a Response object
        if hasattr(result, 'headers'):
            result.headers['X-Response-Time'] = f"{elapsed:.3f}s"

        return result

    return wrapper