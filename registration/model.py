import torch
import torch.nn as nn

class RegistrationCNN(nn.Module):
    def __init__(self, num_rotation_params=3, ct_input_channels=1, xray_input_channels=1):
        super(RegistrationCNN, self).__init__()
        
        # --- 3D CNN for CT Volume ---
        # self.volume_cnn = nn.Sequential(
        #     # Input: (B, ct_input_channels, 64, 64, 64)
        #     nn.Conv3d(ct_input_channels, 16, kernel_size=3, padding=1), nn.ReLU(),
        #     # nn.Conv3d(16, 16, kernel_size=3, padding=1), nn.ReLU(), # Optional deeper block
        #     nn.MaxPool3d(kernel_size=2, stride=2), # (B, 16, 32, 32, 32)
            
        #     nn.Conv3d(16, 16, kernel_size=3, padding=1), nn.ReLU(),
        #     # nn.Conv3d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.MaxPool3d(kernel_size=2, stride=2), # (B, 32, 16, 16, 16)
            
        #     # nn.Conv3d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
        #     # # nn.Conv3d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        #     # nn.MaxPool3d(kernel_size=2, stride=2), # (B, 64, 8, 8, 8)

        #     # nn.Conv3d(64, 128, kernel_size=3, padding=1), nn.ReLU(), # Optional deeper block
        #     # nn.MaxPool3d(kernel_size=2, stride=2), # (B, 128, 4, 4, 4)

        #     # nn.Conv3d(128, 256, kernel_size=3, padding=1), nn.ReLU(), # Optional deeper block
        #     # nn.MaxPool3d(kernel_size=2, stride=2), # (B, 256, 2, 2, 2)

        #     # nn.Conv3d(256, 512, kernel_size=3, padding=1), nn.ReLU(), # Optional deeper block
        #     # nn.MaxPool3d(kernel_size=2, stride=2), # (B, 512, 1, 1, 1)
        #     # # nn.AdaptiveAvgPool3d((1,1,1)) # Output: (B, 64 or 128, 1, 1, 1)
        # )
        # volume_out_channels = 16 * 16 * 16 * 16 # Change if the last Conv3d layer changes (e.g., to 128)
    
        # --- 2D CNN for X-ray Image ---
        self.xray_cnn = nn.Sequential(
            # Input: (B, xray_input_channels, 128, 128)
            nn.Conv2d(xray_input_channels, 16, kernel_size=3, padding=1), nn.ReLU(),
            # nn.Conv2d(16, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 16, 64, 64)
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            # nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 32, 32, 32)
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            # nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 64, 16, 16)

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), # Optional
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 128, 8, 8)

            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(), # Optional
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 256, 4, 4)

            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(), # Optional
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 512, 2, 2)

            nn.Conv2d(512, 1024, kernel_size=3, padding=1), nn.ReLU(), # Optional
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 1024, 1, 1)

            nn.Conv2d(1024, 2048, kernel_size=3, padding=1), nn.ReLU(), # Optional
            nn.MaxPool2d(kernel_size=2, stride=2), # (B, 1024, 1, 1)

            # nn.AdaptiveAvgPool2d((1,1)) # Output: (B, 64 or 128, 1, 1)
        )
        xray_out_channels = 2048 * 1 * 1 # Change if the last Conv2d layer changes (e.g., to 128)

        # --- Fully Connected Layers ---
        self.flatten = nn.Flatten()
        
        # Input features to FC layer will be volume_out_channels + xray_out_channels
        fc_input_features = volume_out_channels + xray_out_channels
        
        self.fc = nn.Sequential(
            nn.Linear(fc_input_features, 128), # Example: 64+64=128 -> 128
            # nn.ReLU(),
            # nn.Linear(512, 256), # Example: 128 -> 128
            nn.ReLU(),
            # nn.Linear(256, 128), # Example: 128 -> 128
            # nn.ReLU(),
            # nn.Dropout(0.5), # Optional for regularization
            nn.Linear(128, num_rotation_params) 
        )

    def forward(self, volume, xray_image):
        volume_features = self.volume_cnn(volume)
        volume_features = self.flatten(volume_features) # Shape: (B, volume_out_channels)
        
        xray_features = self.xray_cnn(xray_image)
        xray_features = self.flatten(xray_features) # Shape: (B, xray_out_channels)
        
        combined_features = torch.cat((volume_features, xray_features), dim=1)
        
        transform_params = self.fc(combined_features)
        return transform_params