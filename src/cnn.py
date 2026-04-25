# =============================================================================
# CNN BUILD MODULE
# =============================================================================

import torch.nn as nn
from . import config as conf

# -----------------------------------------------------------------------------
# Baseline CNN
# -----------------------------------------------------------------------------

class IshiharaCNN(nn.Module):
    """
    CNN for Ishihara chart digit classification.

    Parameters:
    -----------
    num_classes : int, default=conf.NUM_CLASSES
        Number of output classes.
    dropout_rate : float, default=0.5
        Dropout probability in the fully connected layers.
    num_filters : list, default=None
        Number of filters for each convolutional layer.
    fc_units : int, default=256
        Number of neurons in the fully connected layer
    """
    def __init__(
        self,
        num_classes=conf.NUM_CLASSES,
        dropout_rate=0.5,
        num_filters=None,
        fc_units=256
    ):
        super(IshiharaCNN, self).__init__()

        # Default filter sizes if not specified
        if num_filters is None:
            num_filters = [32, 64, 128]

        # ── Convolutional Block 1 ────────────────────────────────────────────
        # Learns low-level features: edges, color patches, textures.
        # Input: (batch_size, 3, 64, 64) → Output: (batch_size, 32, 32, 32).
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=3,    # 3 RGB input channels.
                out_channels=num_filters[0],    # 32 outputs for the next layer.
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(num_filters[0]),    # Normalize across batch & spatial dims.
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)    # Reduces resolution from 64 to 32.
        )

        # ── Convolutional Block 2 ────────────────────────────────────────────
        # Learns mid-level features: corners, curves, color combinations.
        # Input: (batch_size, 32, 32, 32) → Output: (batch_size, 64, 16, 16).
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=num_filters[0],
                out_channels=num_filters[1],
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ── Convolutional Block 3 ────────────────────────────────────────────
        # Learns high-level features: digit shapes, global patterns.
        # Input: (batch_size, 64, 16, 16) → Output: (batch_size, 128, 8, 8).
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(
                in_channels=num_filters[1],
                out_channels=num_filters[2],
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ── Fully Connected Layer ────────────────────────────────────────────
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),    # Reduces from (batch_size, 128, 1, 1) to (batch_size, 128)
            nn.Linear(
                in_features=num_filters[2],
                out_features=fc_units    # Connects to 256 neurons by default.
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(
                in_features=fc_units,
                out_features=num_classes    # Final output 10 classes.
            )
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

# -----------------------------------------------------------------------------
# Bigger CNN
# -----------------------------------------------------------------------------

class IshiharaCNNBig(nn.Module):
    """
    Deep CNN for Ishihara chart digit classification using high-resolution images.
    Features 4 Convolutional blocks and 3 Fully Connected layers.

    Parameters:
    -----------
    num_classes : int, default=conf.NUM_CLASSES
        Number of output classes.
    dropout_rate : float, default=0.5
        Dropout probability in the fully connected layers.
    num_filters : list, default=None
        Number of filters for each convolutional layer.
    fc_units : int, default=256
        Number of neurons in the fully connected layer
    """
    def __init__(
        self,
        num_classes=10, 
        dropout_rate=0.3,    # Lower default dropout since you'll use more parameters
        num_filters=None,
        fc_units=None
    ):
        super(IshiharaCNNBig, self).__init__()

        # Default filter and FC sizes if not specified
        if num_filters is None:
            num_filters = [64, 128, 256, 512]
        if fc_units is None:
            fc_units = [512, 256]

        # ── Convolutional Block 1 ────────────────────────────────────────────
        # Learns low-level features: edges, color patches, textures.
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=num_filters[0], 
                kernel_size=3,
                padding=1
            ),                 
            nn.BatchNorm2d(num_filters[0]),        
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ── Convolutional Block 2 ────────────────────────────────────────────
        # Learns mid-level features: corners, curves, simple dot clusters.
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=num_filters[0],
                out_channels=num_filters[1],
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ── Convolutional Block 3 ────────────────────────────────────────────
        # Learns high-level features: larger digit components, complex color groupings.
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(
                in_channels=num_filters[1],
                out_channels=num_filters[2],
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ── Convolutional Block 4 ────────────────────────────────────────────
        # Learns global object concepts: full digit shapes and background separation.
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(
                in_channels=num_filters[2],
                out_channels=num_filters[3],
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(num_filters[3]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # ── Fully Connected Classifier (3 Layers) ────────────────────────────
        # Adaptive pool ensures output is ALWAYS (batch, num_filters[3], 1, 1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),                                      
            
            # FCL 1: From Conv to first hidden layer
            nn.Linear(num_filters[3], fc_units[0]),            
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),                        
            
            # FCL 2: From first hidden layer to second hidden layer
            nn.Linear(fc_units[0], fc_units[1]),               
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            
            # FCL 3: Output layer (Logits)
            nn.Linear(fc_units[1], num_classes)                
        )

    def forward(self, x):
        x = self.conv_block1(x)    
        x = self.conv_block2(x)    
        x = self.conv_block3(x)    
        x = self.conv_block4(x)
        x = self.global_pool(x)
        x = self.classifier(x)    
        return x

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def count_parameters(model):
    """
    Count and display the total number of trainable parameters in a cnn.
    """
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total trainable parameters: {total:,}')
    return total