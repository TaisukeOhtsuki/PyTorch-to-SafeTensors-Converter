# PyTorch to SafeTensors Converter v3

A high-performance tool to convert PyTorch models (.pt, .pth, .ckpt, .bin) to SafeTensors format.

## Features

- Parallel processing for batch conversion
- Progress tracking
- JSON and HTML reports
- Dry-run validation
- File integrity verification (SHA256)
- Model metadata preservation
- Safe loading (weights_only=True)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic

```bash
# Convert single file
python pt_to_safetensors.py model.pt

# Convert single file with output folder
python pt_to_safetensors.py model.pt ./output

# Convert folder
python pt_to_safetensors.py ./models
```

### Advanced

```bash
# Dry run with verbose output
python pt_to_safetensors.py ./models --dry-run -v

# Parallel processing with 8 workers
python pt_to_safetensors.py ./models -j 8

# Generate HTML report
python pt_to_safetensors.py ./models --html-report
```

## Options

| Option | Description |
|--------|-------------|
| `input` | Input file or folder |
| `output` | Output folder |
| `-v`, `--verbose` | Enable verbose output |
| `-n`, `--dry-run` | Validate without converting |
| `-f`, `--force` | Overwrite existing files |
| `--hash` | Calculate SHA256 hash |
| `--backup` | Backup original files |
| `-j`, `--jobs` | Number of parallel workers |
| `--allow-unsafe` | Allow unsafe file loading |
| `--max-size` | Skip models larger than N GB |
| `--html-report` | Generate HTML report |

## License

MIT License
