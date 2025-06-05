from ..utils.image_processing import (
    ImageHandler,
    FileImageLoader,
    URLImageLoader,
    ImageResizer,
)
from api.inference.mask_creator import create_mask
from PIL import Image
import numpy as np
from controlnet_aux import OpenposeDetector


openpose = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")


class ImageInferenceProcessor:
    """
    A unified class for image inpainting and outpainting operations.
    Simplifies the image loading, mask creation, and inference processes.
    """
    def __init__(
        self,
        segmentation_model=None,
        pipe=None,
    ):
        """Initialize the processor with segmentation model and diffusion pipeline."""
        # Store diffusion pipeline
        self.pipe = pipe
        self.segmentation_model = segmentation_model
        # Initialize image tracking variables
        self.image_handler = None
        self.current_source_type = None
        self.current_image = None
        self.image_width = None
        self.image_height = None
        self.mask_data = None
        self.mask_offset = (0, 0)  # Default mask offset

    def _setup_image_handler(self, source_type):
        """Set up the image handler based on source type (file or URL)."""
        if source_type == "url":
            self.image_handler = ImageHandler(
                loader=URLImageLoader(), resizer=ImageResizer()
            )
        else:  # Default to file handling
            self.image_handler = ImageHandler(
                loader=FileImageLoader(), resizer=ImageResizer()
            )

    def load_image(
        self,
        source,
        width=None,
        height=None,
        source_type="file",
        outpaint=False,
        outpaint_dimensions=None,
        outpaint_position="center"
    ):
        """
        Load and optionally resize/outpaint an image.
        
        Args:
            source: Path to image file or URL
            width: Target width for resizing
            height: Target height for resizing
            source_type: "file" or "url"
            outpaint: Whether to perform outpainting
            outpaint_dimensions: Tuple of (width, height) for outpainting canvas
            outpaint_position: Position of original image on canvas ("left", "right", "center")
        """
        # Set up image handler if needed
        if self.current_source_type != source_type:
            self._setup_image_handler(source_type)
            self.current_source_type = source_type

        # Load and resize the base image
        (
            self.current_image,
            self.image_height,
            self.image_width,
        ) = self.image_handler.load_resize_image(source, width, height)

        # Apply outpainting if requested
        if outpaint and outpaint_dimensions:
            self._apply_outpainting(outpaint_dimensions, outpaint_position)
            
        return self.current_image

    def _apply_outpainting(self, outpaint_dimensions, position="center"):
        """
        Expand the image canvas for outpainting.
        
        Args:
            outpaint_dimensions: Tuple of (width, height) for canvas
            position: Position of original image ("left", "right", "center")
        """
        if not self.current_image:
            raise ValueError("No image loaded. Call load_image first.")
            
        target_width, target_height = outpaint_dimensions

        # Ensure dimensions are at least as large as the original
        target_width = max(target_width, self.image_width)
        target_height = max(target_height, self.image_height)

        # Create a new white canvas
        new_image = Image.new("RGB", (target_width, target_height), (255, 255, 255))

        # Determine position offsets
        if position == "left":
            offset_x = 0
        elif position == "right":
            offset_x = target_width - self.image_width
        else:  # center
            offset_x = (target_width - self.image_width) // 2

        # Vertical positioning (center or top)
        offset_y = (target_height - self.image_height) // 2

        # Paste the original image onto the canvas
        new_image.paste(self.current_image, (offset_x, offset_y))

        # Store the current image and update dimensions
        self.current_image = new_image
        self.image_width, self.image_height = new_image.size
        
        # Store offset for potential mask alignment
        self.mask_offset = (offset_x, offset_y)
        
        return new_image

    def prepare_mask(self, models=None, dilation=10, invert_mask=False, visualize=True, not_included=None):
        """
        Create a mask for the current image.
        
        Args:
            dilation: Dilation amount for the mask
            invert_mask: Whether to invert the mask values
            visualize: Whether to generate visualization
            
        Returns:
            MaskData object containing mask information
        """
        if not self.current_image:
            raise ValueError("No image loaded. Call load_image first.")
        models = models or self.segmentation_model
        not_included = not_included or []
        # Generate the mask
        self.mask_image = create_mask(
            self.current_image, models=models, visualize=visualize, dilation=dilation, not_included=not_included
        )
        
        # Invert the mask if requested
        if invert_mask:
            self.mask_image = Image.fromarray(
                255 - np.array(self.mask_image)
            )
            
        return self.mask_image

    def __call__(
        self,
        prompt,
        negative_prompt="",
        image=None,
        mask_image=None,
        num_inference_steps=30,
        height=None,
        width=None,
        pipe=None,
        auto_prepare_mask=True,
        **kwargs
    ):
        """
        Run inference to generate an inpainted or outpainted image.
        
        Args:
            prompt: Text prompt for generation
            negative_prompt: Negative prompt to avoid
            image: Optional override for the current image
            mask_image: Optional override for the mask
            num_inference_steps: Number of inference steps
            height: Optional override for height
            width: Optional override for width
            pipe: Optional override for the diffusion pipeline
            auto_prepare_mask: Whether to automatically create a mask if none exists
            **kwargs: Additional arguments for the pipeline
            
        Returns:
            Generated image
        """
        # Create mask if needed and not provided
        if mask_image is None and self.mask_image is None and auto_prepare_mask:
            self.prepare_mask()

        # Use provided values or fall back to instance variables
        pipe = pipe if pipe is not None else self.pipe
        if pipe is None:
            raise ValueError("No pipeline provided. Set in constructor or as parameter.")
            
        init_image = image if image is not None else self.current_image
        if init_image is None:
            raise ValueError("No image provided. Load an image first or provide as parameter.")
            
        mask = mask_image if mask_image is not None else (
            self.mask_image if self.mask_image is not None else None
        )
        if mask is None:
            raise ValueError("No mask provided. Create a mask first or provide as parameter.")
            
        # Use provided dimensions or fall back to stored dimensions
        image_height = height if height is not None else self.image_height
        image_width = width if width is not None else self.image_width

        # Run the pipeline
        try:
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                image=init_image,
                mask_image=mask,
                height=image_height,
                width=image_width,
                **kwargs
            ).images[0]
            
            return result
        except Exception as e:
            print(f"Error during inference: {e}")
            print(f"Image dimensions: {init_image.size}, Mask dimensions: {mask.size}")
            raise
