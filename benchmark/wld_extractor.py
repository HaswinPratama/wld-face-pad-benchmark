"""
Weber Local Descriptor (WLD) Feature Extractor for Face Anti-Spoofing
=====================================================================

This module implements WLD feature extraction based on Weber's Law of human perception.
WLD captures differential excitation and gradient orientation - features that are
particularly effective for distinguishing real skin texture from spoofing materials.

Author: M. Haswin Anugrah Pratama
Purpose: Face Anti-Spoofing for Face Recognition Payment (FRP) Systems
"""

import numpy as np
import cv2
from scipy import ndimage
from typing import Tuple, Optional, List, Union
import warnings


class WLDFeatureExtractor:
    """
    Weber Local Descriptor (WLD) Feature Extractor
    
    WLD is based on Weber's Law which states that the ratio of the increment 
    threshold to the background intensity is a constant (ΔI/I = k).
    
    Components:
    1. Differential Excitation (ξ): Captures intensity ratio changes
    2. Gradient Orientation (θ): Captures edge direction information
    
    Parameters:
    -----------
    M : int
        Number of bins for differential excitation quantization (default: 6)
    T : int
        Number of bins for gradient orientation quantization (default: 8)
    radius : int
        Radius for neighborhood sampling (default: 1)
    num_neighbors : int
        Number of neighboring pixels (default: 8)
    use_blocks : bool
        Whether to divide image into blocks for local features (default: False)
    block_size : tuple
        Grid size for block division, e.g., (3, 3) for 9 blocks (default: (3, 3))
    epsilon : float
        Small constant to avoid division by zero (default: 1e-7)
    """
    
    def __init__(
        self,
        M: int = 6,
        T: int = 8,
        radius: int = 1,
        num_neighbors: int = 8,
        use_blocks: bool = False,
        block_size: Tuple[int, int] = (3, 3),
        epsilon: float = 1e-7
    ):
        self.M = M
        self.T = T
        self.radius = radius
        self.num_neighbors = num_neighbors
        self.use_blocks = use_blocks
        self.block_size = block_size
        self.epsilon = epsilon
        
        # Precompute neighbor offsets for circular sampling
        self._compute_neighbor_offsets()
        
        # Precompute Sobel kernels for gradient computation
        self.sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        self.sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    
    def _compute_neighbor_offsets(self):
        """Compute circular neighbor offsets based on radius and num_neighbors."""
        angles = np.linspace(0, 2 * np.pi, self.num_neighbors, endpoint=False)
        self.neighbor_offsets = []
        for angle in angles:
            dx = self.radius * np.cos(angle)
            dy = self.radius * np.sin(angle)
            self.neighbor_offsets.append((dy, dx))  # (row, col) format
    
    def _get_neighbor_values(self, image: np.ndarray) -> np.ndarray:
        """
        Get interpolated neighbor values for all pixels.
        
        Parameters:
        -----------
        image : np.ndarray
            Input grayscale image
            
        Returns:
        --------
        neighbors : np.ndarray
            Array of shape (H, W, num_neighbors) containing neighbor values
        """
        h, w = image.shape
        neighbors = np.zeros((h, w, self.num_neighbors), dtype=np.float32)
        
        # Create coordinate meshgrid
        y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        
        for i, (dy, dx) in enumerate(self.neighbor_offsets):
            # Apply offset to coordinates
            y_shifted = y_coords + dy
            x_shifted = x_coords + dx
            
            # Use bilinear interpolation for sub-pixel sampling
            neighbors[:, :, i] = ndimage.map_coordinates(
                image.astype(np.float32),
                [y_shifted, x_shifted],
                order=1,
                mode='reflect'
            )
        
        return neighbors
    
    def compute_differential_excitation(self, image: np.ndarray) -> np.ndarray:
        """
        Compute Differential Excitation (ξ) component.
        
        Based on Weber's Law: ξ(xc) = arctan(Σ(xi - xc) / xc)
        
        Parameters:
        -----------
        image : np.ndarray
            Input grayscale image (float32, normalized to [0, 1] or [0, 255])
            
        Returns:
        --------
        xi : np.ndarray
            Differential excitation values
        """
        image = image.astype(np.float32)
        neighbors = self._get_neighbor_values(image)
        
        # Center pixel values
        center = image[:, :, np.newaxis]
        
        # Sum of differences: Σ(xi - xc)
        diff_sum = np.sum(neighbors - center, axis=2)
        
        # Differential excitation: ξ = arctan(diff_sum / xc)
        # Add epsilon to avoid division by zero
        xi = np.arctan(diff_sum / (image + self.epsilon))
        
        return xi
    
    def compute_gradient_orientation(self, image: np.ndarray) -> np.ndarray:
        """
        Compute Gradient Orientation (θ) component.
        
        θ = arctan2(Gy, Gx) where Gx and Gy are Sobel gradients
        
        Parameters:
        -----------
        image : np.ndarray
            Input grayscale image
            
        Returns:
        --------
        theta : np.ndarray
            Gradient orientation values in range [0, 2π]
        """
        image = image.astype(np.float32)
        
        # Compute gradients using Sobel operators
        Gx = cv2.filter2D(image, -1, self.sobel_x)
        Gy = cv2.filter2D(image, -1, self.sobel_y)
        
        # Compute orientation: θ = arctan2(Gy, Gx)
        theta = np.arctan2(Gy, Gx)
        
        # Convert to range [0, 2π]
        theta = np.mod(theta, 2 * np.pi)
        
        return theta
    
    def quantize_excitation(self, xi: np.ndarray) -> np.ndarray:
        """
        Quantize differential excitation values to M bins.
        
        Parameters:
        -----------
        xi : np.ndarray
            Differential excitation values (range approximately [-π/2, π/2])
            
        Returns:
        --------
        xi_quantized : np.ndarray
            Quantized values in range [0, M-1]
        """
        # Normalize to [0, 1]
        xi_normalized = (xi + np.pi/2) / np.pi
        xi_normalized = np.clip(xi_normalized, 0, 1 - self.epsilon)
        
        # Quantize to M bins
        xi_quantized = (xi_normalized * self.M).astype(np.int32)
        
        return xi_quantized
    
    def quantize_orientation(self, theta: np.ndarray) -> np.ndarray:
        """
        Quantize gradient orientation values to T bins.
        
        Parameters:
        -----------
        theta : np.ndarray
            Gradient orientation values in range [0, 2π]
            
        Returns:
        --------
        theta_quantized : np.ndarray
            Quantized values in range [0, T-1]
        """
        # Normalize to [0, 1)
        theta_normalized = theta / (2 * np.pi)
        theta_normalized = np.clip(theta_normalized, 0, 1 - self.epsilon)
        
        # Quantize to T bins
        theta_quantized = (theta_normalized * self.T).astype(np.int32)
        
        return theta_quantized
    
    def compute_2d_histogram(
        self,
        xi_quantized: np.ndarray,
        theta_quantized: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute 2D joint histogram of differential excitation and gradient orientation.
        
        Parameters:
        -----------
        xi_quantized : np.ndarray
            Quantized differential excitation values
        theta_quantized : np.ndarray
            Quantized gradient orientation values
        mask : np.ndarray, optional
            Binary mask to specify region of interest
            
        Returns:
        --------
        histogram : np.ndarray
            Flattened 2D histogram of shape (M * T,)
        """
        if mask is not None:
            xi_flat = xi_quantized[mask > 0].flatten()
            theta_flat = theta_quantized[mask > 0].flatten()
        else:
            xi_flat = xi_quantized.flatten()
            theta_flat = theta_quantized.flatten()
        
        # Compute 2D histogram
        histogram, _, _ = np.histogram2d(
            xi_flat,
            theta_flat,
            bins=[self.M, self.T],
            range=[[0, self.M], [0, self.T]]
        )
        
        # Flatten and normalize
        histogram = histogram.flatten()
        histogram = histogram / (np.sum(histogram) + self.epsilon)
        
        return histogram.astype(np.float32)
    
    def extract_wld_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract WLD features from a single-channel image.
        
        Parameters:
        -----------
        image : np.ndarray
            Single-channel image (grayscale or color channel)
            
        Returns:
        --------
        features : np.ndarray
            WLD feature vector
        """
        # Compute WLD components
        xi = self.compute_differential_excitation(image)
        theta = self.compute_gradient_orientation(image)
        
        # Quantize
        xi_q = self.quantize_excitation(xi)
        theta_q = self.quantize_orientation(theta)
        
        if self.use_blocks:
            # Extract features from each block
            h, w = image.shape
            block_h = h // self.block_size[0]
            block_w = w // self.block_size[1]
            
            features_list = []
            for i in range(self.block_size[0]):
                for j in range(self.block_size[1]):
                    # Extract block
                    y_start = i * block_h
                    y_end = (i + 1) * block_h if i < self.block_size[0] - 1 else h
                    x_start = j * block_w
                    x_end = (j + 1) * block_w if j < self.block_size[1] - 1 else w
                    
                    xi_block = xi_q[y_start:y_end, x_start:x_end]
                    theta_block = theta_q[y_start:y_end, x_start:x_end]
                    
                    # Compute histogram for block
                    hist = self.compute_2d_histogram(xi_block, theta_block)
                    features_list.append(hist)
            
            features = np.concatenate(features_list)
        else:
            # Global histogram
            features = self.compute_2d_histogram(xi_q, theta_q)
        
        return features
    
    def extract_color_wld_features(
        self,
        image: np.ndarray,
        color_space: str = 'YCbCr'
    ) -> np.ndarray:
        """
        Extract WLD features from color image using specified color space.
        
        Parameters:
        -----------
        image : np.ndarray
            Input BGR image (OpenCV format)
        color_space : str
            Color space to use: 'YCbCr', 'HSV', 'RGB', 'LAB', or 'gray'
            
        Returns:
        --------
        features : np.ndarray
            Concatenated WLD features from all channels
        """
        if color_space == 'gray':
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return self.extract_wld_features(gray)
        
        # Convert to specified color space
        if color_space == 'YCbCr':
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        elif color_space == 'HSV':
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        elif color_space == 'RGB':
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif color_space == 'LAB':
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        else:
            raise ValueError(f"Unknown color space: {color_space}")
        
        # Extract features from each channel
        features_list = []
        for c in range(3):
            channel = converted[:, :, c]
            channel_features = self.extract_wld_features(channel)
            features_list.append(channel_features)
        
        # Concatenate all channel features
        features = np.concatenate(features_list)
        
        return features
    
    def get_feature_dimension(self, color_space: str = 'YCbCr') -> int:
        """
        Get the dimension of the feature vector.
        
        Parameters:
        -----------
        color_space : str
            Color space used for extraction
            
        Returns:
        --------
        dim : int
            Feature vector dimension
        """
        base_dim = self.M * self.T
        
        if self.use_blocks:
            base_dim *= self.block_size[0] * self.block_size[1]
        
        if color_space == 'gray':
            return base_dim
        else:
            return base_dim * 3  # 3 channels


class WLDVariants:
    """
    Collection of WLD variants for enhanced feature extraction.
    """
    
    @staticmethod
    def multi_scale_wld(
        image: np.ndarray,
        scales: List[int] = [1, 2, 3],
        M: int = 6,
        T: int = 8
    ) -> np.ndarray:
        """
        Extract multi-scale WLD features.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image (BGR)
        scales : list
            List of radius values for multi-scale analysis
        M, T : int
            Quantization parameters
            
        Returns:
        --------
        features : np.ndarray
            Concatenated multi-scale features
        """
        features_list = []
        
        for radius in scales:
            extractor = WLDFeatureExtractor(M=M, T=T, radius=radius)
            features = extractor.extract_color_wld_features(image, 'YCbCr')
            features_list.append(features)
        
        return np.concatenate(features_list)
    
    @staticmethod
    def wld_with_lpq(
        image: np.ndarray,
        wld_extractor: WLDFeatureExtractor,
        lpq_radius: int = 3
    ) -> np.ndarray:
        """
        Combine WLD with Local Phase Quantization (LPQ) features.
        
        This combination is particularly effective as WLD captures intensity
        changes while LPQ captures phase information (blur-invariant).
        
        Parameters:
        -----------
        image : np.ndarray
            Input image (BGR)
        wld_extractor : WLDFeatureExtractor
            WLD feature extractor instance
        lpq_radius : int
            Radius for LPQ computation
            
        Returns:
        --------
        features : np.ndarray
            Combined WLD + LPQ features
        """
        # Extract WLD features
        wld_features = wld_extractor.extract_color_wld_features(image, 'YCbCr')
        
        # Extract LPQ features (simplified implementation)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lpq_features = WLDVariants._compute_lpq(gray, lpq_radius)
        
        return np.concatenate([wld_features, lpq_features])
    
    @staticmethod
    def _compute_lpq(image: np.ndarray, radius: int = 3) -> np.ndarray:
        """
        Simplified Local Phase Quantization implementation.
        """
        from scipy.ndimage import uniform_filter
        
        # Compute STFT-like response using uniform filters
        win_size = 2 * radius + 1
        
        # Frequency responses (simplified)
        freqs = []
        for fx in [1, 2]:
            for fy in [0, 1]:
                if fx == 0 and fy == 0:
                    continue
                # Create complex filter
                x = np.arange(-radius, radius + 1)
                y = np.arange(-radius, radius + 1)
                xx, yy = np.meshgrid(x, y)
                
                # Gabor-like filter
                kernel_real = np.cos(2 * np.pi * (fx * xx + fy * yy) / win_size)
                kernel_imag = np.sin(2 * np.pi * (fx * xx + fy * yy) / win_size)
                
                # Gaussian window
                gaussian = np.exp(-(xx**2 + yy**2) / (2 * (radius/2)**2))
                kernel_real *= gaussian
                kernel_imag *= gaussian
                
                # Filter responses
                resp_real = cv2.filter2D(image.astype(np.float32), -1, kernel_real)
                resp_imag = cv2.filter2D(image.astype(np.float32), -1, kernel_imag)
                
                freqs.append(resp_real)
                freqs.append(resp_imag)
        
        # Binarize and compute histogram
        binary_code = np.zeros_like(image, dtype=np.uint8)
        for i, freq in enumerate(freqs[:8]):  # Use 8 responses
            binary_code += ((freq >= 0).astype(np.uint8) << i)
        
        # Compute histogram
        hist, _ = np.histogram(binary_code.flatten(), bins=256, range=(0, 256))
        hist = hist.astype(np.float32) / (np.sum(hist) + 1e-7)
        
        return hist


def preprocess_face(
    image: np.ndarray,
    target_size: Tuple[int, int] = (64, 64),
    face_detector: Optional[object] = None
) -> np.ndarray:
    """
    Preprocess face image for WLD feature extraction.
    
    Parameters:
    -----------
    image : np.ndarray
        Input BGR image
    target_size : tuple
        Target size for face normalization
    face_detector : object, optional
        Face detector (if None, assumes image is already a face crop)
        
    Returns:
    --------
    face : np.ndarray
        Preprocessed face image
    """
    if face_detector is not None:
        # Detect face and crop
        # This is a placeholder - implement based on your face detector
        pass
    
    # Resize to target size
    face = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    return face


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Create sample image (gradient for testing)
    test_image = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(64):
        for j in range(64):
            test_image[i, j] = [i * 4, j * 4, (i + j) * 2]
    
    # Initialize extractor
    extractor = WLDFeatureExtractor(M=6, T=8, use_blocks=False)
    
    # Extract features
    features = extractor.extract_color_wld_features(test_image, 'YCbCr')
    
    print(f"Feature dimension: {len(features)}")
    print(f"Expected dimension: {extractor.get_feature_dimension('YCbCr')}")
    print(f"Feature range: [{features.min():.4f}, {features.max():.4f}]")
    print(f"Feature sum: {features.sum():.4f}")