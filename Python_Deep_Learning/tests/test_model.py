import torch
from cnn_pipeline import CustomCNN

def test_cnn_output_shape():
    """Verify the CNN returns the correct output dimensions for a given input."""
    
    num_classes = 80
    model = CustomCNN(num_classes=num_classes)
    # Simulate a batch of 2 images (3 channels, 224x224 pixels)
    mock_input = torch.randn(2, 3, 224, 224) 
    output = model(mock_input)
    
    # Output shape should match (batch_size, num_classes)
    assert output.shape == (2, num_classes), f"Expected shape (2, {num_classes}), got {output.shape}"