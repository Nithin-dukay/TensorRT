# Contributing to TensorRT Multi-Modal Deployment Tool

Thank you for your interest in contributing to the TensorRT Multi-Modal Deployment Tool! This document provides guidelines for contributing to this project.

## How to Contribute

### Reporting Issues

If you encounter bugs or have feature requests:

1. Check if the issue already exists in [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
2. If not, create a new issue with:
   - Clear title and description
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Environment details (GPU, CUDA version, TensorRT version)
   - Relevant logs or error messages

### Adding Model Profiles

To add support for a new model:

1. Add a profile entry in `model_profiles.yaml`:
```yaml
your-model:
  pattern: "your-model-pattern"
  model_type: "multimodal"  # or vision, language, audio
  framework: "transformers"  # or diffusers
  inputs:
    - name: "input_name"
      shape: [1, ...]
      dtype: "float32"
  outputs:
    - name: "output_name"
      shape: [1, ...]
      dtype: "float32"
  optimization:
    precision: "fp16"
    workspace_size: 4096
    max_batch_size: 8
```

2. Test the profile with your model
3. Create an example configuration in `examples/`
4. Update the README with the new model

### Code Contributions

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes following the coding guidelines below
4. Test your changes thoroughly
5. Commit with clear messages: `git commit -m "Add feature: description"`
6. Push to your fork: `git push origin feature/your-feature`
7. Create a Pull Request

### Coding Guidelines

- Follow PEP 8 style guide for Python code
- Add docstrings to all functions and classes
- Include type hints where appropriate
- Add comments for complex logic
- Keep functions focused and modular
- Handle errors gracefully with informative messages

### Testing

Before submitting a PR:

1. Verify Python syntax: `python3 -m py_compile *.py src/*.py`
2. Test with at least one model from each category (vision, language, audio, multimodal)
3. Ensure Docker build works: `docker build -t test .`
4. Test both native and Docker deployment modes

### Documentation

- Update README.md if adding new features
- Add examples for new functionality
- Update docstrings and inline comments
- Include usage examples in commit messages

## Development Setup

```bash
# Clone the repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

## Pull Request Process

1. Ensure your code passes all syntax checks
2. Update documentation as needed
3. Add yourself to contributors if this is your first contribution
4. Request review from maintainers
5. Address review feedback promptly
6. Once approved, maintainers will merge your PR

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the technical merits
- Help others learn and grow

## Questions?

- Open a discussion in GitHub Discussions
- Ask in the TensorRT forums
- Tag maintainers in issues for urgent matters

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.

Thank you for contributing to making multi-modal model deployment easier for everyone!
