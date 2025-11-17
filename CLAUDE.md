# CLAUDE.md - AI Assistant Guide

## Project Overview

This is a **Garment-based Segmentation Application** that performs targeted garment segmentation by matching a reference garment image to clothing worn by a person in another image. The application combines two AI models:

1. **SegFormer** - For semantic segmentation of clothing items
2. **Fashion-CLIP** - For garment classification and matching

### Key Features
- Targeted garment segmentation based on reference images
- Support for 18 different clothing classes and accessories
- Interactive Gradio web interface
- Consistent image sizing for visualization
- Multiple output modes (original, segmentation map, overlay)

## Codebase Structure

```
.
├── app.py                 # Main Gradio application entry point
├── models.py              # Model loading and initialization
├── constants.py           # Class definitions, mappings, and color schemes
├── segmentation.py        # Core segmentation logic using SegFormer
├── classification.py      # Garment classification using Fashion-CLIP
├── utils.py               # Helper functions for image processing
├── requirements.txt       # Python dependencies
├── README.md              # User-facing documentation
├── .gitignore            # Git ignore patterns
└── __init__.py           # Package initialization
```

### File Responsibilities

#### `app.py` (139 lines)
- **Purpose**: Main application entry point with Gradio UI
- **Key Functions**:
  - `create_interface()`: Builds the Gradio interface
- **Important Details**:
  - Defines `FIXED_IMAGE_SIZE = (400, 400)` for consistent output
  - Custom CSS styling for enhanced UI/UX
  - Two-column layout: upload controls on left, results gallery on right
  - Supports multiple image sources: upload, webcam, clipboard

#### `models.py` (22 lines)
- **Purpose**: Centralized model loading and initialization
- **Key Functions**:
  - `load_segformer_model()`: Loads SegFormer model and processor
  - `load_clip_model()`: Loads Fashion-CLIP model and processor
- **Models Used**:
  - SegFormer: `mattmdjaga/segformer_b2_clothes`
  - Fashion-CLIP: `patrickjohncyh/fashion-clip`
- **Important**: Models are loaded once at module import time and reused

#### `constants.py` (169 lines)
- **Purpose**: All constant definitions and mappings
- **Key Components**:
  - `class_names`: 18 segmentation classes (Background, Hat, Hair, Upper-clothes, etc.)
  - `color_map`: Matplotlib colormap for visualization
  - `garment_to_segments`: Maps garment types to related body segments
  - `fashion_categories`: 70+ fashion item categories for CLIP
  - `fashion_clip_to_segformer`: Maps CLIP categories to SegFormer classes
  - `category_to_segment_mapping`: Detailed segment mappings per category

#### `segmentation.py` (151 lines)
- **Purpose**: Core segmentation logic using SegFormer
- **Key Functions**:
  - `segment_image(image, selected_classes, show_original, show_segmentation, show_overlay, fixed_size)`: Main segmentation function
  - `identify_garment_segformer(image)`: Identifies dominant garment using SegFormer
- **Process Flow**:
  1. Preprocess image with SegFormer processor
  2. Run inference
  3. Upsample logits to original image size
  4. Apply class filtering if specified
  5. Generate colored segmentation map
  6. Create overlay visualization
  7. Generate legend
- **Returns**: List of PIL Images (original, segmentation, overlay, legend)

#### `classification.py` (72 lines)
- **Purpose**: Garment classification using Fashion-CLIP
- **Key Functions**:
  - `identify_garment_clip(image)`: Identifies garment type using CLIP
  - `get_segments_for_garment(garment_image)`: Main entry point for garment-to-segment mapping
- **Process Flow**:
  1. Use Fashion-CLIP to classify garment image
  2. Map CLIP category to SegFormer class
  3. Determine which segments to include
  4. Fallback to SegFormer if CLIP mapping unavailable
- **Returns**: `(selected_classes, segformer_idx, result_text)`

#### `utils.py` (35 lines)
- **Purpose**: Utility functions for image processing
- **Key Functions**:
  - `process_url(url, ...)`: Process image from URL
  - `process_person_and_garment(person_image, garment_image, ...)`: Main processing pipeline
- **Process Flow**:
  1. Validate inputs
  2. Get segments for garment image
  3. Segment person image with selected classes
  4. Return results with descriptive text

## Core Architecture

### Data Flow

```
User Upload (Person + Garment Images)
    ↓
utils.process_person_and_garment()
    ↓
classification.get_segments_for_garment(garment_image)
    ├─→ Fashion-CLIP classification
    ├─→ Map to SegFormer classes
    └─→ Determine target segments
    ↓
segmentation.segment_image(person_image, selected_classes)
    ├─→ SegFormer inference
    ├─→ Class filtering
    ├─→ Visualization generation
    └─→ Return images + legend
    ↓
Display in Gradio Gallery
```

### Model Pipeline

1. **Classification Stage** (Fashion-CLIP):
   - Input: Garment reference image
   - Process: Compare against 70+ fashion categories
   - Output: Category + confidence + SegFormer class mapping

2. **Segmentation Stage** (SegFormer):
   - Input: Person image + target classes
   - Process: Semantic segmentation with class filtering
   - Output: Segmentation map, colored visualization, overlay

3. **Visualization Stage**:
   - Original image (resized to 400x400)
   - Colored segmentation map
   - Overlay (50% transparency)
   - Legend showing active classes

## Key Conventions

### Code Style
- **Imports**: Organized by standard library → third-party → local modules
- **Functions**: Use docstrings for all public functions
- **Naming**: Snake_case for functions and variables
- **Constants**: UPPER_CASE for module-level constants
- **Type Hints**: Not currently used but recommended for new code

### Image Processing
- **Color Space**: RGB (PIL Image format)
- **Size Consistency**: All outputs resized to `FIXED_IMAGE_SIZE` for UI consistency
- **Tensor Operations**: PyTorch for model inference
- **Visualization**: Matplotlib for colormaps and legends

### Segmentation Classes (18 total)
```python
0: Background      7: Dress           14: Left-arm
1: Hat             8: Belt            15: Right-arm
2: Hair            9: Left-shoe       16: Bag
3: Sunglasses     10: Right-shoe      17: Scarf
4: Upper-clothes  11: Face
5: Skirt          12: Left-leg
6: Pants          13: Right-leg
```

### Garment Mappings
- **Single Items**: Hat, Belt, Bag → Single class
- **Upper Body**: Shirts, jackets → Upper-clothes + arms
- **Lower Body**: Pants, skirts → Pants/Skirt + legs
- **Full Body**: Dress → Multiple segments (clothes + limbs)
- **Accessories**: Scarf → Scarf + face + hair

## Development Workflows

### Setting Up Development Environment

```bash
# Clone repository
git clone <repo-url>
cd Easel_Assignment_Segformer_Fashion_Clip

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Start the Gradio server
python app.py

# Access at http://127.0.0.1:7860
```

### Testing Changes

#### Manual Testing Checklist:
1. **Upload Person Image**: Test with various poses and outfits
2. **Upload Garment Image**: Test different garment types
3. **Verify Classification**: Check detection accuracy in result text
4. **Verify Segmentation**: Ensure correct body parts are segmented
5. **Check Visualization**: Verify all three output modes (original, segmentation, overlay)
6. **Test Edge Cases**: No person, no garment, unclear images

#### Common Test Scenarios:
- **Upper Body Garments**: T-shirts, jackets, hoodies
- **Lower Body Garments**: Jeans, pants, skirts
- **Full Body**: Dresses, suits
- **Accessories**: Hats, bags, scarves
- **Multiple People**: Should segment primary person
- **Partial Views**: Ensure graceful handling

### Adding New Features

#### Adding a New Garment Category:

1. **Update `constants.py`**:
   ```python
   # Add to fashion_categories
   fashion_categories.append("new_garment_type")

   # Add mapping to SegFormer class
   fashion_clip_to_segformer["new_garment_type"] = 4  # or appropriate class

   # Add detailed segment mapping
   category_to_segment_mapping["new_garment_type"] = ["Upper-clothes", "Left-arm", "Right-arm"]
   ```

2. **Test classification** with sample images

3. **Verify segmentation** produces expected output

#### Modifying Segmentation Logic:

1. **Edit `segmentation.py`**: Modify `segment_image()` function
2. **Consider**:
   - Maintain fixed_size parameter for consistency
   - Preserve output format (list of PIL Images)
   - Update legend generation if adding new visualizations

#### Enhancing UI:

1. **Edit `app.py`**: Modify `create_interface()`
2. **Update CSS** in the `gr.HTML()` block
3. **Maintain**: Responsive layout, consistent image sizes

## Dependencies and Models

### Python Dependencies
```
torch>=1.10.0           # Deep learning framework
torchvision>=0.11.1     # Vision utilities
transformers>=4.15.0    # HuggingFace models
Pillow>=8.4.0          # Image processing
requests>=2.26.0        # HTTP requests
matplotlib>=3.5.0       # Visualization
gradio>=3.19.0         # Web interface
numpy>=1.21.0          # Numerical operations
```

### Pre-trained Models

#### SegFormer (mattmdjaga/segformer_b2_clothes)
- **Type**: Semantic segmentation
- **Architecture**: SegFormer B2
- **Classes**: 18 fashion-related classes
- **Input**: RGB images (any size)
- **Output**: Segmentation logits
- **Loading Time**: ~5-10 seconds on first run
- **Memory**: ~500MB

#### Fashion-CLIP (patrickjohncyh/fashion-clip)
- **Type**: Vision-language model
- **Architecture**: CLIP adapted for fashion
- **Training**: Specialized on fashion images
- **Input**: Image + text prompts
- **Output**: Similarity scores
- **Loading Time**: ~5-10 seconds on first run
- **Memory**: ~400MB

### Model Caching
- Models are downloaded to HuggingFace cache (`~/.cache/huggingface/`)
- First run requires internet connection
- Subsequent runs use cached models

## Best Practices for AI Assistants

### When Making Changes

1. **Read Before Writing**:
   - Always read existing files before modifying
   - Understand the current implementation
   - Preserve existing functionality

2. **Maintain Consistency**:
   - Follow existing code style
   - Use existing utility functions
   - Maintain the modular structure

3. **Test Changes**:
   - Verify imports work
   - Check for syntax errors
   - Test with sample inputs
   - Ensure UI remains functional

4. **Update Documentation**:
   - Update README.md for user-facing changes
   - Update this CLAUDE.md for architectural changes
   - Add docstrings for new functions

### Common Pitfall Avoidance

1. **Image Size Inconsistency**:
   - Always use `fixed_size` parameter
   - Resize all outputs uniformly
   - Don't hardcode sizes in individual functions

2. **Model Loading**:
   - Don't reload models in functions
   - Use the pre-loaded instances from `models.py`
   - Be aware of memory constraints

3. **Class Index Mapping**:
   - Double-check indices match `class_names` list
   - Indices are 0-based
   - Background is always class 0

4. **Gradio Updates**:
   - Use `gr.update()` for conditional UI updates
   - Maintain input/output parameter alignment
   - Test all UI interactions after changes

### Code Review Checklist

- [ ] Imports are organized and necessary
- [ ] Functions have docstrings
- [ ] No hardcoded paths or values
- [ ] Error handling for user inputs
- [ ] Consistent image sizing
- [ ] No model reloading in loops
- [ ] Gradio components properly connected
- [ ] Comments explain complex logic
- [ ] No commented-out debug code
- [ ] File follows module's responsibility

## Common Tasks

### Task: Add a New Visualization Mode

**Steps**:
1. Add checkbox in `app.py` UI
2. Modify `segment_image()` in `segmentation.py` to handle new mode
3. Update return values and Gradio outputs
4. Test with various images

**Example**:
```python
# In app.py
show_heatmap = gr.Checkbox(label="Show Heatmap", value=False)

# In segmentation.py
if show_heatmap:
    heatmap = create_heatmap(logits)  # Implement this
    outputs.append(heatmap)
```

### Task: Improve Classification Accuracy

**Approaches**:
1. **Expand Categories**: Add more specific categories to `fashion_categories`
2. **Adjust Mappings**: Refine `category_to_segment_mapping` for better segment selection
3. **Ensemble Method**: Combine CLIP and SegFormer predictions with weighted voting
4. **Confidence Thresholding**: Fall back to SegFormer for low CLIP confidence

### Task: Optimize Performance

**Areas**:
1. **Model Inference**:
   - Use GPU if available
   - Batch processing for multiple images
   - Model quantization

2. **Image Processing**:
   - Optimize resize operations
   - Cache processed images
   - Lazy loading for visualizations

3. **UI Responsiveness**:
   - Add progress indicators
   - Async processing for long operations
   - Thumbnail previews before full processing

### Task: Debug Segmentation Issues

**Diagnostic Steps**:
1. Check garment classification output in result text
2. Verify segment mapping is appropriate
3. Examine segmentation map for correct regions
4. Test with simpler, high-contrast images
5. Check model outputs (logits, predictions)

**Common Issues**:
- **Wrong segments selected**: Check `garment_to_segments` mapping
- **No detection**: Image may not contain clear garment
- **Partial segmentation**: Adjust segment combinations
- **Background included**: Verify class filtering logic

## Testing and Debugging

### Debug Mode

Add this to `app.py` for verbose output:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Testing Individual Components

```python
# Test segmentation only
from segmentation import segment_image
from PIL import Image

img = Image.open("test_image.jpg")
results = segment_image(img, ["Upper-clothes", "Left-arm", "Right-arm"])

# Test classification only
from classification import identify_garment_clip

garment = Image.open("garment.jpg")
category, idx, confidence = identify_garment_clip(garment)
print(f"Detected: {category} (confidence: {confidence}%)")
```

### Performance Profiling

```python
import time

start = time.time()
# Your code here
print(f"Execution time: {time.time() - start:.2f}s")
```

## Git Workflow

### Branch Strategy
- `main`: Stable, production-ready code
- Feature branches: `feature/description` or `claude/session-id`
- Development on designated branches only

### Commit Guidelines

**Good Commits**:
```bash
git commit -m "Add support for new garment category: swimwear"
git commit -m "Fix segmentation overlay transparency issue"
git commit -m "Improve UI responsiveness with async processing"
```

**Commit Message Format**:
- Start with verb: Add, Fix, Update, Remove, Refactor
- Be specific about what changed
- Reference issues if applicable

### Before Committing

1. **Test thoroughly**: Ensure app runs without errors
2. **Remove debug code**: Clean up print statements and temporary code
3. **Update documentation**: Reflect changes in README/CLAUDE.md
4. **Check .gitignore**: Don't commit model files, cache, or temporary files

### Ignored Files (.gitignore)
- Python cache: `__pycache__/`, `*.pyc`
- Virtual environments: `venv/`, `env/`
- Model files: `*.pth`, `*.pt`, `*.bin`, `models/`
- Gradio outputs: `flagged/`, `tmp/`
- IDE files: `.idea/`, `.vscode/`
- Logs: `*.log`, `logs/`

## Troubleshooting

### Model Download Issues
```bash
# Clear HuggingFace cache
rm -rf ~/.cache/huggingface/

# Re-run application to download fresh models
python app.py
```

### Memory Issues
```python
# In models.py, add device management
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
```

### UI Not Loading
```bash
# Check Gradio version
pip show gradio

# Update if needed
pip install --upgrade gradio

# Clear browser cache and reload
```

### Segmentation Accuracy Issues
1. Check input image quality
2. Verify person is clearly visible
3. Ensure garment is distinct in reference image
4. Try different garment categories
5. Check if garment type is in supported categories

## Future Enhancements (Ideas)

1. **Multi-person Support**: Segment garments on all people in image
2. **Color Matching**: Consider garment color in addition to type
3. **Style Transfer**: Apply garment style to person image
4. **Video Support**: Process video frames for garment tracking
5. **Custom Training**: Fine-tune models on specific fashion datasets
6. **API Endpoint**: REST API for programmatic access
7. **Batch Processing**: Upload multiple images at once
8. **Export Options**: Save results in various formats
9. **Mobile Optimization**: Responsive design for mobile devices
10. **Real-time Processing**: Webcam feed segmentation

## Contact and Support

- **Repository**: Check README.md for repository URL
- **Issues**: Report bugs and feature requests via GitHub Issues
- **Documentation**: Refer to README.md for user guide

---

**Last Updated**: 2025-11-17
**Version**: 1.0
**For**: AI Assistants (Claude, etc.)
