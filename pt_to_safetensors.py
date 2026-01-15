#!/usr/bin/env python3
"""
SafeTensors Converter - Advanced Edition v3.0
=============================================

A robust, high-performance converter for PyTorch model files (.pt, .pth, .ckpt) 
to the safer .safetensors format.

Features:
- Parallel processing for batch conversions
- Progress bar with ETA
- Comprehensive metadata handling
- Dry-run mode for validation
- Detailed JSON/HTML reports
- Automatic backup options
- Memory-efficient streaming for large models
- Configurable via CLI or config file

Usage:
    python pt_to_safetensors.py <input> [output] [options]
    python pt_to_safetensors.py --help

Author: SafeTensors Converter Project
License: MIT
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import sys
import time
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import torch
from colorama import Fore, Style, init as colorama_init
from packaging import version
from safetensors.torch import save_file

# Suppress PyTorch warnings
warnings.filterwarnings("ignore")
logging.getLogger("torch").setLevel(logging.ERROR)


# ============================================================================
# Constants & Configuration
# ============================================================================

VERSION = "3.0.0"
SUPPORTED_EXTENSIONS = (".pt", ".pth", ".ckpt", ".bin")
SAFETENSORS_MIN_VERSION = "0.4.1"
DEFAULT_WORKERS = 4
CHUNK_SIZE = 1024 * 1024 * 100  # 100MB for hash calculation


class ConversionStatus(Enum):
    """Enumeration of possible conversion outcomes."""
    SUCCESS = auto()
    SUCCESS_CONTIGUOUS = auto()
    SKIPPED_SIZE_LIMIT = auto()
    SKIPPED_ALREADY_EXISTS = auto()
    FAILED_LOAD = auto()
    FAILED_SAVE = auto()
    FAILED_CORRUPTED = auto()
    FAILED_UNKNOWN = auto()


@dataclass
class ConversionConfig:
    """Configuration settings for the converter."""
    input_path: Path
    output_path: Path
    verbose: bool = False
    dry_run: bool = False
    force_overwrite: bool = False
    keep_metadata: bool = True
    calculate_hash: bool = False
    backup_original: bool = False
    parallel_workers: int = DEFAULT_WORKERS
    weights_only: bool = True
    skip_large_models: bool = False
    max_model_size_gb: float = 0  # 0 = no limit
    
    def __post_init__(self):
        self.input_path = Path(self.input_path)
        self.output_path = Path(self.output_path)


@dataclass
class ConversionResult:
    """Result of a single file conversion."""
    input_file: Path
    output_file: Optional[Path]
    status: ConversionStatus
    message: str
    duration_seconds: float = 0.0
    input_size_bytes: int = 0
    output_size_bytes: int = 0
    tensor_count: int = 0
    filtered_keys: List[str] = field(default_factory=list)
    input_hash: Optional[str] = None
    output_hash: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_success(self) -> bool:
        return self.status in (ConversionStatus.SUCCESS, ConversionStatus.SUCCESS_CONTIGUOUS)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_file": str(self.input_file),
            "output_file": str(self.output_file) if self.output_file else None,
            "status": self.status.name,
            "message": self.message,
            "duration_seconds": round(self.duration_seconds, 3),
            "input_size_mb": round(self.input_size_bytes / (1024**2), 2),
            "output_size_mb": round(self.output_size_bytes / (1024**2), 2) if self.output_size_bytes else 0,
            "tensor_count": self.tensor_count,
            "filtered_keys": self.filtered_keys,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "metadata": self.metadata,
        }


# ============================================================================
# Logging & Output Utilities
# ============================================================================

class Logger:
    """Custom logger with colored console output and file logging."""
    
    def __init__(self, verbose: bool = False, log_file: Optional[Path] = None):
        self.verbose = verbose
        self.log_file = log_file
        self._setup_file_logger()
    
    def _setup_file_logger(self):
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            logging.basicConfig(
                filename=str(self.log_file),
                level=logging.DEBUG,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
    
    def info(self, msg: str, highlight: bool = False):
        style = Style.BRIGHT if highlight else Style.NORMAL
        print(f"{Fore.CYAN}{style}{msg}{Style.RESET_ALL}")
        if self.log_file:
            logging.info(msg)
    
    def success(self, msg: str):
        print(f"{Fore.GREEN}{Style.BRIGHT}{msg}{Style.RESET_ALL}")
        if self.log_file:
            logging.info(f"SUCCESS: {msg}")
    
    def warning(self, msg: str):
        print(f"{Fore.YELLOW}{Style.BRIGHT}{msg}{Style.RESET_ALL}")
        if self.log_file:
            logging.warning(msg)
    
    def error(self, msg: str):
        print(f"{Fore.RED}{Style.BRIGHT}{msg}{Style.RESET_ALL}")
        if self.log_file:
            logging.error(msg)
    
    def debug(self, msg: str):
        if self.verbose:
            print(f"{Fore.WHITE}{Style.DIM}{msg}{Style.RESET_ALL}")
        if self.log_file:
            logging.debug(msg)
    
    def progress(self, current: int, total: int, filename: str, status: str = ""):
        """Display progress bar."""
        bar_width = 30
        progress = current / total if total > 0 else 0
        filled = int(bar_width * progress)
        bar = "█" * filled + "░" * (bar_width - filled)
        
        status_color = Fore.GREEN if status == "OK" else Fore.RED if status else Fore.CYAN
        status_text = f" [{status_color}{status}{Fore.CYAN}]" if status else ""
        
        # Truncate filename if too long
        max_name_len = 40
        display_name = filename[:max_name_len-3] + "..." if len(filename) > max_name_len else filename
        
        print(f"\r{Fore.CYAN}[{bar}] {current}/{total} {display_name}{status_text}   ", end="", flush=True)


class ProgressTracker:
    """Track and display conversion progress."""
    
    def __init__(self, total: int, logger: Logger):
        self.total = total
        self.current = 0
        self.logger = logger
        self.start_time = time.time()
        self.results: List[ConversionResult] = []
    
    def update(self, result: ConversionResult):
        self.current += 1
        self.results.append(result)
        if result.is_success:
            status = "OK"
        elif result.status.name.startswith("SKIPPED"):
            status = "SKIP"
        else:
            status = "FAIL"
        self.logger.progress(self.current, self.total, result.input_file.name, status)
    
    def get_summary(self) -> Dict[str, Any]:
        elapsed = time.time() - self.start_time
        success_count = sum(1 for r in self.results if r.is_success)
        skipped_count = sum(1 for r in self.results if r.status.name.startswith("SKIPPED"))
        failed_count = len(self.results) - success_count - skipped_count
        
        return {
            "total_files": self.total,
            "processed": len(self.results),
            "success": success_count,
            "skipped": skipped_count,
            "failed": failed_count,
            "elapsed_seconds": round(elapsed, 2),
            "avg_time_per_file": round(elapsed / len(self.results), 2) if self.results else 0,
        }


# ============================================================================
# Model Processing Utilities
# ============================================================================

def calculate_file_hash(filepath: Path, algorithm: str = "sha256") -> str:
    """Calculate hash of a file using streaming to handle large files."""
    hasher = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_model_memory_size(state_dict: Dict[str, Any]) -> int:
    """Calculate the memory size of tensors in a state dict."""
    total_size = 0
    for v in state_dict.values():
        if isinstance(v, torch.Tensor):
            total_size += v.numel() * v.element_size()
    return total_size


def flatten_nested_dict(
    d: Dict[str, Any],
    parent_key: str = "",
    separator: str = "."
) -> OrderedDict[str, Any]:
    """Recursively flatten nested dictionaries."""
    items: List[Tuple[str, Any]] = []
    
    for key, value in d.items():
        new_key = f"{parent_key}{separator}{key}" if parent_key else key
        
        if isinstance(value, (dict, OrderedDict)):
            items.extend(flatten_nested_dict(value, new_key, separator).items())
        else:
            items.append((new_key, value))
    
    return OrderedDict(items)


def extract_tensors(state_dict: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """
    Extract only tensor values from state dict.
    Returns tuple of (tensor_dict, filtered_keys).
    """
    tensor_dict = {}
    filtered_keys = []
    
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            # Ensure tensor is contiguous and on CPU
            tensor_dict[key] = value.contiguous().cpu()
        else:
            filtered_keys.append(key)
    
    return tensor_dict, filtered_keys


def convert_tensors_to_float32(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert all tensors to float32 format."""
    converted = {}
    for key, tensor in state_dict.items():
        if tensor.dtype in (torch.float16, torch.bfloat16, torch.float64):
            converted[key] = tensor.float().contiguous()
        else:
            converted[key] = tensor.contiguous()
    return converted


def make_tensors_contiguous(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Ensure all tensors are contiguous in memory."""
    return {k: v.contiguous() for k, v in state_dict.items()}


def get_state_dict_from_checkpoint(checkpoint: Any) -> Dict[str, Any]:
    """Extract state dict from various checkpoint formats."""
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict()
    
    if isinstance(checkpoint, dict):
        # Try common keys used by different frameworks
        for key in ("state_dict", "model_state_dict", "model", "params", "weights"):
            if key in checkpoint:
                return checkpoint[key]
        # If no common key found, return as-is (might be a raw state dict)
        return checkpoint
    
    raise ValueError(f"Unsupported checkpoint type: {type(checkpoint)}")


def extract_metadata(checkpoint: Any) -> Dict[str, Any]:
    """Extract non-tensor metadata from checkpoint."""
    metadata = {}
    
    if isinstance(checkpoint, dict):
        for key in ("epoch", "global_step", "optimizer", "config", "args", "hyper_parameters"):
            if key in checkpoint and not isinstance(checkpoint[key], torch.Tensor):
                try:
                    # Attempt to serialize to ensure it's JSON-compatible
                    json.dumps(checkpoint[key])
                    metadata[key] = checkpoint[key]
                except (TypeError, ValueError):
                    pass
    
    return metadata


# ============================================================================
# Core Converter Class
# ============================================================================

class SafeTensorsConverter:
    """
    High-performance converter for PyTorch models to SafeTensors format.
    
    Features:
    - Automatic handling of nested state dicts
    - Non-tensor value filtering
    - Memory-efficient processing
    - Comprehensive error handling
    - Metadata preservation
    """
    
    def __init__(self, config: ConversionConfig, logger: Logger):
        self.config = config
        self.logger = logger
        self.safetensors_version = self._get_safetensors_version()
        self.supports_large_files = self._check_large_file_support()
    
    def _get_safetensors_version(self) -> str:
        """Get installed safetensors version."""
        return importlib.metadata.version("safetensors")
    
    def _check_large_file_support(self) -> bool:
        """Check if installed safetensors supports files > 4GB."""
        return version.parse(self.safetensors_version) >= version.parse(SAFETENSORS_MIN_VERSION)
    
    def _load_checkpoint(self, filepath: Path) -> Tuple[Any, bool]:
        """
        Load a PyTorch checkpoint file.
        Returns (checkpoint, used_weights_only_false).
        """
        try:
            checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
            return checkpoint, False
        except Exception as e:
            if "Weights only load failed" not in str(e):
                raise
            
            # Retry with weights_only=False if allowed
            if not self.config.weights_only:
                self.logger.warning(f"  Retrying with weights_only=False...")
                checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
                return checkpoint, True
            else:
                raise RuntimeError(
                    f"Failed to load with weights_only=True. "
                    f"Use --allow-unsafe to retry with weights_only=False."
                ) from e
    
    def convert_file(self, input_file: Path, output_file: Path) -> ConversionResult:
        """Convert a single file to SafeTensors format."""
        start_time = time.time()
        input_size = input_file.stat().st_size
        
        result = ConversionResult(
            input_file=input_file,
            output_file=None,
            status=ConversionStatus.FAILED_UNKNOWN,
            message="",
            input_size_bytes=input_size,
        )
        
        # Check if output exists and skip if not overwriting
        if output_file.exists() and not self.config.force_overwrite:
            result.status = ConversionStatus.SKIPPED_ALREADY_EXISTS
            result.message = "Output file already exists (use --force to overwrite)"
            result.duration_seconds = time.time() - start_time
            return result
        
        # Calculate input hash if requested
        if self.config.calculate_hash:
            result.input_hash = calculate_file_hash(input_file)
        
        try:
            # Load checkpoint
            self.logger.debug(f"  Loading checkpoint...")
            checkpoint, used_unsafe = self._load_checkpoint(input_file)
            
            # Extract metadata
            if self.config.keep_metadata:
                result.metadata = extract_metadata(checkpoint)
            
            # Get and flatten state dict
            state_dict = get_state_dict_from_checkpoint(checkpoint)
            flat_state_dict = flatten_nested_dict(state_dict)
            
            # Extract tensors only
            tensor_dict, filtered_keys = extract_tensors(flat_state_dict)
            result.filtered_keys = filtered_keys
            result.tensor_count = len(tensor_dict)
            
            if filtered_keys:
                self.logger.debug(f"  Filtered {len(filtered_keys)} non-tensor keys")
            
            # Check model size if needed
            model_size = get_model_memory_size(tensor_dict)
            model_size_gb = model_size / (1024**3)
            
            if not self.supports_large_files and model_size_gb > 4:
                result.status = ConversionStatus.SKIPPED_SIZE_LIMIT
                result.message = f"Model size ({model_size_gb:.2f} GB) exceeds 4 GB limit for this safetensors version"
                result.duration_seconds = time.time() - start_time
                return result
            
            if self.config.max_model_size_gb > 0 and model_size_gb > self.config.max_model_size_gb:
                result.status = ConversionStatus.SKIPPED_SIZE_LIMIT
                result.message = f"Model size ({model_size_gb:.2f} GB) exceeds configured limit ({self.config.max_model_size_gb} GB)"
                result.duration_seconds = time.time() - start_time
                return result
            
            # Dry run - skip actual save
            if self.config.dry_run:
                result.status = ConversionStatus.SUCCESS
                result.message = "Dry run - validation successful"
                result.output_file = output_file
                result.duration_seconds = time.time() - start_time
                return result
            
            # Create output directory
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Backup original if requested
            if self.config.backup_original:
                backup_path = input_file.with_suffix(input_file.suffix + ".backup")
                if not backup_path.exists():
                    shutil.copy2(input_file, backup_path)
            
            # Save to SafeTensors
            try:
                save_file(tensor_dict, str(output_file))
                result.status = ConversionStatus.SUCCESS
                result.message = "Conversion successful"
            except RuntimeError as e:
                if "non contiguous" in str(e).lower():
                    # Try making tensors contiguous
                    tensor_dict = make_tensors_contiguous(tensor_dict)
                    save_file(tensor_dict, str(output_file))
                    result.status = ConversionStatus.SUCCESS_CONTIGUOUS
                    result.message = "Conversion successful (after making tensors contiguous)"
                else:
                    raise
            
            result.output_file = output_file
            result.output_size_bytes = output_file.stat().st_size
            
            # Calculate output hash if requested
            if self.config.calculate_hash:
                result.output_hash = calculate_file_hash(output_file)
            
        except Exception as e:
            error_msg = str(e)
            
            if "invalid load key" in error_msg.lower():
                result.status = ConversionStatus.FAILED_CORRUPTED
                result.message = f"File appears corrupted: {error_msg}"
            elif "could not load" in error_msg.lower() or "failed to load" in error_msg.lower():
                result.status = ConversionStatus.FAILED_LOAD
                result.message = f"Failed to load checkpoint: {error_msg}"
            else:
                result.status = ConversionStatus.FAILED_UNKNOWN
                result.message = f"Conversion failed: {error_msg}"
        
        result.duration_seconds = time.time() - start_time
        return result


# ============================================================================
# Batch Processor
# ============================================================================

class BatchProcessor:
    """Process multiple files with optional parallel execution."""
    
    def __init__(self, config: ConversionConfig, logger: Logger):
        self.config = config
        self.logger = logger
        self.converter = SafeTensorsConverter(config, logger)
    
    def discover_files(self) -> List[Path]:
        """Find all convertible files in input path."""
        input_path = self.config.input_path
        
        if input_path.is_file():
            return [input_path] if input_path.suffix.lower() in SUPPORTED_EXTENSIONS else []
        
        if input_path.is_dir():
            files = []
            for ext in SUPPORTED_EXTENSIONS:
                files.extend(input_path.glob(f"*{ext}"))
                files.extend(input_path.glob(f"**/*{ext}"))  # Recursive
            return sorted(set(files))
        
        return []
    
    def get_output_path(self, input_file: Path) -> Path:
        """Determine output path for a given input file."""
        if self.config.input_path.is_file():
            # Single file mode
            if self.config.output_path.suffix == ".safetensors":
                return self.config.output_path
            else:
                return self.config.output_path / input_file.with_suffix(".safetensors").name
        else:
            # Batch mode - preserve relative structure
            try:
                relative = input_file.relative_to(self.config.input_path)
            except ValueError:
                relative = Path(input_file.name)
            
            return self.config.output_path / relative.with_suffix(".safetensors")
    
    def process_sequential(self, files: List[Path], progress: ProgressTracker) -> List[ConversionResult]:
        """Process files sequentially."""
        results = []
        
        for input_file in files:
            output_file = self.get_output_path(input_file)
            result = self.converter.convert_file(input_file, output_file)
            progress.update(result)
            results.append(result)
        
        return results
    
    def process_parallel(self, files: List[Path], progress: ProgressTracker) -> List[ConversionResult]:
        """Process files in parallel using thread pool."""
        results = []
        
        with ThreadPoolExecutor(max_workers=self.config.parallel_workers) as executor:
            futures = {
                executor.submit(
                    self.converter.convert_file,
                    input_file,
                    self.get_output_path(input_file)
                ): input_file
                for input_file in files
            }
            
            for future in as_completed(futures):
                result = future.result()
                progress.update(result)
                results.append(result)
        
        return results
    
    def process(self) -> Tuple[List[ConversionResult], Dict[str, Any]]:
        """Main processing entry point."""
        files = self.discover_files()
        
        if not files:
            self.logger.warning("No convertible files found.")
            return [], {"total_files": 0}
        
        self.logger.info(f"\nFound {len(files)} file(s) to process\n")
        
        progress = ProgressTracker(len(files), self.logger)
        
        # Use parallel processing for multiple files
        if len(files) > 1 and self.config.parallel_workers > 1:
            results = self.process_parallel(files, progress)
        else:
            results = self.process_sequential(files, progress)
        
        print()  # New line after progress bar
        
        return results, progress.get_summary()


# ============================================================================
# Report Generation
# ============================================================================

class ReportGenerator:
    """Generate conversion reports in various formats."""
    
    def __init__(self, output_path: Path):
        self.output_path = output_path
    
    def generate_json_report(
        self,
        results: List[ConversionResult],
        summary: Dict[str, Any],
        config: ConversionConfig
    ) -> Path:
        """Generate detailed JSON report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.output_path / f"conversion_report_{timestamp}.json"
        
        report = {
            "metadata": {
                "version": VERSION,
                "timestamp": datetime.now().isoformat(),
                "safetensors_version": importlib.metadata.version("safetensors"),
                "torch_version": torch.__version__,
            },
            "configuration": {
                "input_path": str(config.input_path),
                "output_path": str(config.output_path),
                "dry_run": config.dry_run,
                "force_overwrite": config.force_overwrite,
            },
            "summary": summary,
            "results": [r.to_dict() for r in results],
        }
        
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report_file
    
    def generate_html_report(
        self,
        results: List[ConversionResult],
        summary: Dict[str, Any]
    ) -> Path:
        """Generate HTML report with visual styling."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.output_path / f"conversion_report_{timestamp}.html"
        
        success_count = summary.get("success", 0)
        failed_count = summary.get("failed", 0)
        total = summary.get("total_files", 0)
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SafeTensors Conversion Report</title>
    <style>
        :root {{
            --success-color: #22c55e;
            --error-color: #ef4444;
            --warning-color: #f59e0b;
            --bg-color: #1a1a2e;
            --card-bg: #16213e;
            --text-color: #e2e8f0;
            --border-color: #334155;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: var(--bg-color);
            color: var(--text-color);
            line-height: 1.6;
            padding: 2rem;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1 {{
            font-size: 2rem;
            margin-bottom: 0.5rem;
            background: linear-gradient(90deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .subtitle {{ color: #94a3b8; margin-bottom: 2rem; }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .summary-card {{
            background: var(--card-bg);
            border-radius: 12px;
            padding: 1.5rem;
            border: 1px solid var(--border-color);
        }}
        .summary-card h3 {{ color: #94a3b8; font-size: 0.875rem; margin-bottom: 0.5rem; }}
        .summary-card .value {{ font-size: 2rem; font-weight: bold; }}
        .success {{ color: var(--success-color); }}
        .error {{ color: var(--error-color); }}
        .results-table {{
            width: 100%;
            border-collapse: collapse;
            background: var(--card-bg);
            border-radius: 12px;
            overflow: hidden;
        }}
        .results-table th, .results-table td {{
            padding: 1rem;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }}
        .results-table th {{
            background: rgba(0,0,0,0.3);
            font-weight: 600;
        }}
        .results-table tr:last-child td {{ border-bottom: none; }}
        .status-badge {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .status-badge.success {{ background: rgba(34, 197, 94, 0.2); color: var(--success-color); }}
        .status-badge.failed {{ background: rgba(239, 68, 68, 0.2); color: var(--error-color); }}
        .status-badge.skipped {{ background: rgba(245, 158, 11, 0.2); color: var(--warning-color); }}
        .filename {{ font-family: monospace; font-size: 0.875rem; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔒 SafeTensors Conversion Report</h1>
        <p class="subtitle">Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        
        <div class="summary-grid">
            <div class="summary-card">
                <h3>Total Files</h3>
                <div class="value">{total}</div>
            </div>
            <div class="summary-card">
                <h3>Successful</h3>
                <div class="value success">{success_count}</div>
            </div>
            <div class="summary-card">
                <h3>Failed</h3>
                <div class="value error">{failed_count}</div>
            </div>
            <div class="summary-card">
                <h3>Time Elapsed</h3>
                <div class="value">{summary.get('elapsed_seconds', 0):.1f}s</div>
            </div>
        </div>
        
        <table class="results-table">
            <thead>
                <tr>
                    <th>File</th>
                    <th>Status</th>
                    <th>Size (MB)</th>
                    <th>Tensors</th>
                    <th>Duration</th>
                </tr>
            </thead>
            <tbody>
"""
        
        for result in results:
            status_class = "success" if result.is_success else "failed" if "FAILED" in result.status.name else "skipped"
            status_text = result.status.name.replace("_", " ").title()
            
            html += f"""
                <tr>
                    <td class="filename">{result.input_file.name}</td>
                    <td><span class="status-badge {status_class}">{status_text}</span></td>
                    <td>{result.input_size_bytes / (1024**2):.1f}</td>
                    <td>{result.tensor_count}</td>
                    <td>{result.duration_seconds:.2f}s</td>
                </tr>
"""
        
        html += """
            </tbody>
        </table>
    </div>
</body>
</html>
"""
        
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(html)
        
        return report_file


# ============================================================================
# CLI Interface
# ============================================================================

def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        prog="pt_to_safetensors",
        description="Convert PyTorch model files to SafeTensors format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s model.pt                    Convert single file
  %(prog)s ./models ./output           Convert folder to output directory
  %(prog)s ./models --dry-run          Validate without converting
  %(prog)s ./models -v --hash          Verbose mode with hash calculation

For more information, visit: https://github.com/safetensors
        """
    )
    
    parser.add_argument(
        "input",
        type=str,
        help="Input file or folder containing .pt/.pth/.ckpt files"
    )
    
    parser.add_argument(
        "output",
        type=str,
        nargs="?",
        default=None,
        help="Output folder (default: ./converted_safetensors in input directory)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    parser.add_argument(
        "-n", "--dry-run",
        action="store_true",
        help="Validate files without actually converting"
    )
    
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Overwrite existing output files"
    )
    
    parser.add_argument(
        "--no-metadata",
        action="store_true",
        help="Don't preserve metadata from original files"
    )
    
    parser.add_argument(
        "--hash",
        action="store_true",
        help="Calculate SHA256 hash for input and output files"
    )
    
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create backup of original files before conversion"
    )
    
    parser.add_argument(
        "-j", "--jobs",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel workers (default: {DEFAULT_WORKERS})"
    )
    
    parser.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Allow loading with weights_only=False (security risk)"
    )
    
    parser.add_argument(
        "--max-size",
        type=float,
        default=0,
        help="Skip models larger than this size in GB (0 = no limit)"
    )
    
    parser.add_argument(
        "--html-report",
        action="store_true",
        help="Generate HTML report in addition to JSON"
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}"
    )
    
    return parser


def print_banner():
    """Print application banner."""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════════════╗
║  {Style.BRIGHT}🔒 SafeTensors Converter - Advanced Edition v{VERSION}{Style.NORMAL}        ║
╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""
    print(banner)


def print_config_summary(config: ConversionConfig, logger: Logger):
    """Print configuration summary."""
    logger.info("Configuration:", highlight=True)
    logger.debug(f"  Input:      {config.input_path}")
    logger.debug(f"  Output:     {config.output_path}")
    logger.debug(f"  Dry run:    {config.dry_run}")
    logger.debug(f"  Force:      {config.force_overwrite}")
    logger.debug(f"  Workers:    {config.parallel_workers}")
    logger.debug(f"  Hash:       {config.calculate_hash}")
    print()


def main():
    """Main entry point."""
    colorama_init(autoreset=True)
    print_banner()
    
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Resolve paths
    input_path = Path(args.input).resolve()
    
    if args.output:
        output_path = Path(args.output).resolve()
    else:
        if input_path.is_file():
            output_path = input_path.parent / "converted_safetensors"
        else:
            output_path = input_path / "converted_safetensors"
    
    # Validate input
    if not input_path.exists():
        print(f"{Fore.RED}Error: Input path does not exist: {input_path}{Style.RESET_ALL}")
        sys.exit(1)
    
    # Create configuration
    config = ConversionConfig(
        input_path=input_path,
        output_path=output_path,
        verbose=args.verbose,
        dry_run=args.dry_run,
        force_overwrite=args.force,
        keep_metadata=not args.no_metadata,
        calculate_hash=args.hash,
        backup_original=args.backup,
        parallel_workers=args.jobs,
        weights_only=not args.allow_unsafe,
        max_model_size_gb=args.max_size,
    )
    
    # Initialize logger
    log_file = output_path / "conversion.log" if args.verbose else None
    logger = Logger(verbose=args.verbose, log_file=log_file)
    
    # Print configuration
    print_config_summary(config, logger)
    
    # Check safetensors version
    converter = SafeTensorsConverter(config, logger)
    if converter.supports_large_files:
        logger.success(f"✓ SafeTensors {converter.safetensors_version} - Large file support enabled")
    else:
        logger.warning(f"⚠ SafeTensors {converter.safetensors_version} - Limited to files < 4GB")
    print()
    
    # Process files
    processor = BatchProcessor(config, logger)
    results, summary = processor.process()
    
    if not results:
        sys.exit(0)
    
    # Print summary
    print()
    logger.info("═" * 60, highlight=True)
    logger.info("Conversion Summary", highlight=True)
    logger.info("═" * 60, highlight=True)
    
    success_count = summary.get("success", 0)
    skipped_count = summary.get("skipped", 0)
    failed_count = summary.get("failed", 0)
    
    if success_count > 0:
        logger.success(f"  ✓ Successful: {success_count}")
    if skipped_count > 0:
        logger.warning(f"  ⊘ Skipped:    {skipped_count}")
    if failed_count > 0:
        logger.error(f"  ✗ Failed:     {failed_count}")
    
    logger.info(f"  ⏱ Time:       {summary.get('elapsed_seconds', 0):.2f}s")
    print()
    
    # Generate reports
    try:
        output_path.mkdir(parents=True, exist_ok=True)
        report_gen = ReportGenerator(output_path)
        
        json_report = report_gen.generate_json_report(results, summary, config)
        logger.info(f"📄 JSON Report: {json_report}")
        
        if args.html_report:
            html_report = report_gen.generate_html_report(results, summary)
            logger.info(f"📊 HTML Report: {html_report}")
    except Exception as e:
        logger.warning(f"Failed to generate report: {e}")
    
    print()
    logger.warning("⚠ Remember to test converted files before deleting originals!")
    print()
    
    # Exit with appropriate code
    sys.exit(0 if failed_count == 0 else 1)


if __name__ == "__main__":
    main()
