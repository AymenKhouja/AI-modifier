from abc import ABC, abstractmethod
from typing import List, Union, Optional
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from transformers import ImageSegmentationPipeline
from dataclasses import dataclass

@dataclass
class MaskMetadata:
    labels: List[str]
    mask_dict : dict
    width : int
    height : int 
    mask_image : np.ndarray


def segment_image(image: Image.Image, models: list[ImageSegmentationPipeline] | None):
    """Segment the image using the given models."""
    if isinstance(models, ImageSegmentationPipeline):
        models = [models]
    if models is None:
        raise ValueError("No segmentation models provided.")
    
    results = []
    for segmenter in models:
        try:
            results.extend(segmenter(image))
        except Exception as e:
            print(f"Error segmenting image with {segmenter.__class__.__name__}: {e}")
            continue
    return results


def filter_mask(results: list[dict], not_included: list[str]):
    """Filter the mask based on the given labels."""
    return {result["label"].lower(): result["mask"] for result in results if result["label"].lower() not in not_included}

def compose_mask(mask_dict: dict):
    """Generate a mask based on the given results."""
    width, height = next(iter(mask_dict.values())).size[:2]
    mask_image = np.zeros((height, width), dtype=np.uint8)
    for label in mask_dict.keys():
        mask = mask_dict.get(label)
        mask_image = np.maximum(mask_image, mask)
    return mask_image

def dilate_mask(mask: np.ndarray, edge_width: int):
    """Dilate mask"""
    kernel = np.ones((edge_width, edge_width), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def create_mask(image : Image.Image, models: list[ImageSegmentationPipeline] | ImageSegmentationPipeline | None = None, visualize: bool = False, dilation: int = 0, not_included: list[str] = None):
    """Perform segmentation, mask creation, and visualize the result."""
    segmentation_results = segment_image(image, models)
    mask_dict = filter_mask(segmentation_results, not_included)
    mask_image = compose_mask(mask_dict)

    print("mask shape before dilation: ",mask_image.shape)
    # Display images
    if visualize:
        ImageVisualizer.display_images(image, mask_image)

    # Dilate the mask using the selected strategy
    if dilation:
        mask_image = dilate_mask(mask_image, edge_width=dilation)
    
    return mask_image

class ImageVisualizer:
    """Handles visualizing the image and mask."""

    @staticmethod
    def display_images(original_image: Image.Image, mask_image: np.ndarray):
        """Display the original image and mask overlay."""
        plt.imshow(original_image)
        plt.imshow(mask_image, alpha=0.5)
        plt.title("Image with Mask Overlay")
        plt.axis("off")
        plt.show()

    @staticmethod
    def compose_image_with_mask(image: Image.Image, mask: np.ndarray):
        """Compose an image with an RGBA mask."""
        mask_image = Image.fromarray(mask).convert("RGBA")
        alpha_channel = np.array(mask_image)[:, :, 0]

        alpha_mask = np.array(mask_image)
        alpha_mask[:, :, 3] = np.where(alpha_channel == 255, 100, 0)

        alpha_image = Image.fromarray(alpha_mask, mode="RGBA")
        composed = Image.alpha_composite(image.convert("RGBA"), alpha_image)

        return composed
        