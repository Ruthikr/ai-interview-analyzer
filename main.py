import os
import traceback
import logging
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from interview_analyzer import InterviewAnalyzer

# Load environment variables
load_dotenv()

# Logging config
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Interview Analysis API",
    description="Robust API for analyzing interview responses using AI, with strict error handling.",
    version="1.0.0"
)

# === Request Models ===

class AnalyzeRequest(BaseModel):
    interview_questions: List[Dict[str, Any]]
    role: Optional[str] = "General"
    mode: Optional[str] = "balanced"

class AnalyzeFileRequest(BaseModel):
    input_file_path: str
    output_file_path: Optional[str] = None

# === Initialize Analyzer ===

try:
    analyzer = InterviewAnalyzer(api_key=os.getenv('OPENAI_API_KEY'))
except Exception as e:
    logging.error(f"Analyzer init failed: {e}")
    analyzer = None

# === Middleware: Last-resort error catch (even error in exception handler is caught) ===

@app.middleware("http")
async def catch_middleware_exceptions(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        error_type = type(exc).__name__
        tb = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        logging.error(f"Middleware exception: {error_type}: {str(exc)}\n{tb}")
        return JSONResponse(
            status_code=400, 
            content={
                "error": "MIDDLEWARE_EXCEPTION",
                "type": error_type,
                "detail": str(exc),
                "traceback": tb[:2000]
            }
        )

# === Universal Exception Handlers ===

@app.exception_handler(Exception)
async def universal_error_handler(request: Request, exc: Exception):
    error_type = type(exc).__name__
    tb = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    logging.error(f"Unhandled exception: {error_type} {str(exc)}\n{tb}")
    return JSONResponse(
        status_code=400,
        content={
            "error": "UNEXPECTED_ERROR",
            "type": error_type,
            "detail": str(exc),
            "context": {"method": request.method, "url": str(request.url)},
            "traceback": tb[:2000]
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Handles HTTP errors thrown explicitly
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "HTTP_ERROR",
            "detail": exc.detail,
            "context": {"method": request.method, "url": str(request.url)}
        }
    )

# === Endpoints ===

@app.get("/")
async def root():
    try:
        is_ready = analyzer is not None
        return {
            "message": "Interview Analysis API is running",
            "analyzer_ready": is_ready
        }
    except Exception as e:
        return JSONResponse(
            status_code=200, 
            content={
                "error": "HEALTH_CHECK_ERROR",
                "detail": str(e)
            }
        )

@app.post("/analyze")
async def analyze_interview(request: AnalyzeRequest):
    try:
        valid_modes = ["strict", "generous", "balanced"]
        if request.mode.lower() not in valid_modes:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "INVALID_MODE",
                    "detail": f"Mode must be one of: {valid_modes}"
                }
            )
        if not request.interview_questions:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "NO_QUESTIONS",
                    "detail": "interview_questions cannot be empty"
                }
            )
        if analyzer is None:
            return JSONResponse(
                status_code=503,
                content={
                    "error": "SERVICE_UNAVAILABLE",
                    "detail": "InterviewAnalyzer not initialized. Check API key."
                }
            )
        result = analyzer.analyze_interview(
            interview_data=request.interview_questions,
            role=request.role,
            mode=request.mode
        )
        return result.model_dump()
    except FileNotFoundError as fnf:
        return JSONResponse(
            status_code=404,
            content={
                "error": "FILE_NOT_FOUND",
                "detail": str(fnf)
            }
        )
    except ValueError as ve:
        return JSONResponse(
            status_code=400,
            content={
                "error": "VALIDATION_ERROR",
                "detail": str(ve)
            }
        )
    except Exception as e:
        error_type = type(e).__name__
        tb = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
        logging.error(f"/analyze error: {error_type}: {str(e)}\n{tb}")
        return JSONResponse(
            status_code=400,
            content={
                "error": "PROCESSING_ERROR",
                "type": error_type,
                "detail": str(e),
                "traceback": tb[:2000]
            }
        )

@app.post("/analyze-file")
async def analyze_interview_file(request: AnalyzeFileRequest):
    try:
        if analyzer is None:
            return JSONResponse(
                status_code=503,
                content={
                    "error": "SERVICE_UNAVAILABLE",
                    "detail": "InterviewAnalyzer not initialized. Check API key."
                }
            )
        result = analyzer.process_interview_file(
            input_file=request.input_file_path,
            output_file=request.output_file_path
        )
        return {
            "message": "File analysis successfully completed",
            "input_file": request.input_file_path,
            "output_file": request.output_file_path or f"{request.input_file_path}_evaluation.json",
            "results": result
        }
    except FileNotFoundError:
        return JSONResponse(
            status_code=404,
            content={
                "error": "FILE_NOT_FOUND",
                "detail": f"Input file not found: {request.input_file_path}"
            }
        )
    except ValueError as ve:
        return JSONResponse(
            status_code=400,
            content={
                "error": "VALIDATION_ERROR",
                "detail": str(ve)
            }
        )
    except Exception as e:
        error_type = type(e).__name__
        tb = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
        logging.error(f"/analyze-file error: {error_type}: {str(e)}\n{tb}")
        return JSONResponse(
            status_code=400,
            content={
                "error": "PROCESSING_ERROR",
                "type": error_type,
                "detail": str(e),
                "traceback": tb[:2000]
            }
        )

@app.get("/modes")
async def get_evaluation_modes():
    # This should not break (robust, error-tolerant pattern)
    try:
        return {
            "modes": {
                "strict": {
                    "description": "Rigorous assessment with high standards for technical depth and communication",
                    "suitable_for": "Senior roles, critical positions, technical excellence requirements"
                },
                "generous": {
                    "description": "Supportive assessment focusing on potential and effort over perfection",
                    "suitable_for": "Junior roles, entry-level positions, growth-oriented hiring"
                },
                "balanced": {
                    "description": "Industry-standard assessment balancing technical skills and soft skills",
                    "suitable_for": "Most standard roles, general hiring practices"
                }
            }
        }
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": "MODES_ENDPOINT_ERROR", "detail": str(e)}
        )

# Optionally, override any other handlers for non-existent endpoints (universal fallback for /badpath)
@app.exception_handler(404)
async def not_found_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=404,
        content={
            "error": "ENDPOINT_NOT_FOUND",
            "detail": f"Path {request.url.path} does not exist."
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
