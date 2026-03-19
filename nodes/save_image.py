import json
import os
import re
import logging
from datetime import datetime

import numpy as np
import folder_paths  # type: ignore
from PIL import Image, PngImagePlugin
import piexif

from ..services.service_registry import ServiceRegistry
from ..metadata_collector.metadata_processor import MetadataProcessor
from ..metadata_collector import get_metadata

logger = logging.getLogger(__name__)


class TomSaveImage:
    NAME = "Save Image (TomMiniNodes)"
    CATEGORY = "Lora Manager/utils"
    DESCRIPTION = "Save final images with embedded generation metadata and optional workflow/JSON sidecar data."

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "process_image"
    OUTPUT_NODE = True

    # Matches patterns like:
    # %seed%
    # %model:20%
    # %date:yyyy-MM-dd_hhmmss%
    pattern_format = re.compile(r"(%[^%]+%)")

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "ComfyUI",
                        "tooltip": (
                            "Base filename for saved images. Supports format patterns like "
                            "%seed%, %width%, %height%, %model%, %date%, %pprompt:32%, etc."
                        ),
                    },
                ),
                "file_format": (
                    ["png", "jpeg", "webp"],
                    {
                        "tooltip": (
                            "Image format to save as. PNG preserves quality, "
                            "JPEG is smaller, WebP balances size and quality."
                        )
                    },
                ),
            },
            "optional": {
                "lossless_webp": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When enabled, saves WebP images with lossless compression.",
                    },
                ),
                "quality": (
                    "INT",
                    {
                        "default": 100,
                        "min": 1,
                        "max": 100,
                        "tooltip": "Compression quality for JPEG and lossy WebP formats (1-100).",
                    },
                ),
                "embed_workflow": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Embeds workflow data into image metadata when supported.",
                    },
                ),
                "save_json_sidecar": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Saves a .json sidecar next to each image with collected metadata.",
                    },
                ),
                "add_counter_to_filename": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Adds an incremental counter to filenames to prevent overwriting.",
                    },
                ),
            },
            "hidden": {
                "id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    # -------------------------------------------------------------------------
    # Metadata helpers
    # -------------------------------------------------------------------------

    def get_lora_hash(self, lora_name):
        """Look up a LoRA hash by filename via the registered scanner service."""
        try:
            scanner = ServiceRegistry.get_service_sync("lora_scanner")
            if scanner is None:
                return None
            return scanner.get_hash_by_filename(lora_name)
        except Exception as e:
            logger.warning(f"Could not resolve LoRA hash for '{lora_name}': {e}")
            return None

    def get_checkpoint_hash(self, checkpoint_path):
        """Look up a checkpoint hash by filename via the registered scanner service."""
        try:
            if not checkpoint_path:
                return None

            scanner = ServiceRegistry.get_service_sync("checkpoint_scanner")
            if scanner is None:
                return None

            checkpoint_name = os.path.basename(str(checkpoint_path))
            checkpoint_name = os.path.splitext(checkpoint_name)[0]
            return scanner.get_hash_by_filename(checkpoint_name)
        except Exception as e:
            logger.warning(f"Could not resolve checkpoint hash for '{checkpoint_path}': {e}")
            return None

    def collect_metadata_dict(self, unique_id, prompt=None):
        """Collect node metadata as a plain dictionary."""
        metadata_dict = {}

        try:
            raw_metadata = get_metadata()
            metadata_dict = MetadataProcessor.to_dict(raw_metadata, unique_id) or {}
        except Exception as e:
            logger.warning(f"Failed to collect metadata for node id '{unique_id}': {e}")
            metadata_dict = {}

        # Fallback prompt, if collector did not populate it
        if prompt and "prompt" not in metadata_dict:
            try:
                metadata_dict["prompt"] = str(prompt)
            except Exception:
                pass

        return metadata_dict

    def format_metadata(self, metadata_dict):
        """
        Format metadata into a familiar parameters-style text block.
        Example:
            prompt
            Negative prompt: ...
            Steps: 20, Sampler: Euler a Karras, CFG scale: 7, Seed: 1234, ...
        """
        if not metadata_dict:
            return ""

        def add_param_if_not_none(param_list, label, value):
            if value is not None:
                param_list.append(f"{label}: {value}")

        prompt = metadata_dict.get("prompt", "") or ""
        negative_prompt = metadata_dict.get("negative_prompt", "") or ""
        loras_text = metadata_dict.get("loras", "") or ""

        lora_hashes = {}

        if loras_text:
            prompt_with_loras = f"{prompt}\n{loras_text}".strip()
            lora_matches = re.findall(r"<lora:([^:]+):([^>]+)>", loras_text)

            for lora_name, _strength in lora_matches:
                hash_value = self.get_lora_hash(lora_name)
                if hash_value:
                    lora_hashes[lora_name] = hash_value
        else:
            prompt_with_loras = prompt

        metadata_parts = [prompt_with_loras] if prompt_with_loras else []

        if negative_prompt:
            metadata_parts.append(f"Negative prompt: {negative_prompt}")

        params = []

        if "steps" in metadata_dict:
            add_param_if_not_none(params, "Steps", metadata_dict.get("steps"))

        sampler_name = None
        scheduler_name = None

        sampler_mapping = {
            "euler": "Euler",
            "euler_ancestral": "Euler a",
            "dpm_2": "DPM2",
            "dpm_2_ancestral": "DPM2 a",
            "heun": "Heun",
            "dpm_fast": "DPM fast",
            "dpm_adaptive": "DPM adaptive",
            "lms": "LMS",
            "dpmpp_2s_ancestral": "DPM++ 2S a",
            "dpmpp_sde": "DPM++ SDE",
            "dpmpp_sde_gpu": "DPM++ SDE",
            "dpmpp_2m": "DPM++ 2M",
            "dpmpp_2m_sde": "DPM++ 2M SDE",
            "dpmpp_2m_sde_gpu": "DPM++ 2M SDE",
            "ddim": "DDIM",
        }

        scheduler_mapping = {
            "normal": "Simple",
            "karras": "Karras",
            "exponential": "Exponential",
            "sgm_uniform": "SGM Uniform",
            "sgm_quadratic": "SGM Quadratic",
        }

        sampler = metadata_dict.get("sampler")
        scheduler = metadata_dict.get("scheduler")

        if sampler is not None:
            sampler_name = sampler_mapping.get(sampler, sampler)

        if scheduler is not None:
            scheduler_name = scheduler_mapping.get(scheduler, scheduler)

        if sampler_name:
            if scheduler_name:
                params.append(f"Sampler: {sampler_name} {scheduler_name}")
            else:
                params.append(f"Sampler: {sampler_name}")

        if "guidance" in metadata_dict:
            add_param_if_not_none(params, "CFG scale", metadata_dict.get("guidance"))
        elif "cfg_scale" in metadata_dict:
            add_param_if_not_none(params, "CFG scale", metadata_dict.get("cfg_scale"))
        elif "cfg" in metadata_dict:
            add_param_if_not_none(params, "CFG scale", metadata_dict.get("cfg"))

        if "seed" in metadata_dict:
            add_param_if_not_none(params, "Seed", metadata_dict.get("seed"))

        if "size" in metadata_dict:
            add_param_if_not_none(params, "Size", metadata_dict.get("size"))

        checkpoint = metadata_dict.get("checkpoint")
        if checkpoint:
            checkpoint_name = os.path.basename(str(checkpoint))
            checkpoint_name = os.path.splitext(checkpoint_name)[0]
            model_hash = self.get_checkpoint_hash(checkpoint)

            if model_hash:
                params.append(f"Model hash: {model_hash[:10]}, Model: {checkpoint_name}")
            else:
                params.append(f"Model: {checkpoint_name}")

        if lora_hashes:
            lora_hash_parts = [f"{name}: {hash_value[:10]}" for name, hash_value in lora_hashes.items()]
            params.append(f"Lora hashes: \"{', '.join(lora_hash_parts)}\"")

        if params:
            metadata_parts.append(", ".join(params))

        return "\n".join(metadata_parts).strip()

    # -------------------------------------------------------------------------
    # Filename helpers
    # -------------------------------------------------------------------------

    def sanitize_filename_component(self, value):
        """Remove illegal filename characters and normalize whitespace."""
        if value is None:
            return ""

        value = str(value)
        value = value.replace("\n", " ").replace("\r", " ")
        value = re.sub(r'[<>:"/\\|?*\x00-\x1F]', "_", value)
        value = re.sub(r"\s+", " ", value).strip()
        return value

    def format_filename(self, filename, metadata_dict):
        """Substitute supported %patterns% in the filename."""
        if not metadata_dict:
            return self.sanitize_filename_component(filename)

        segments = re.findall(self.pattern_format, filename)
        for segment in segments:
            parts = segment.replace("%", "").split(":")
            key = parts[0]

            replacement = None

            if key == "seed" and "seed" in metadata_dict:
                replacement = str(metadata_dict.get("seed", ""))

            elif key == "width" and "size" in metadata_dict:
                size = metadata_dict.get("size", "x")
                if isinstance(size, str) and "x" in size:
                    replacement = str(size.split("x")[0])
                elif isinstance(size, (list, tuple)) and len(size) >= 2:
                    replacement = str(size[0])

            elif key == "height" and "size" in metadata_dict:
                size = metadata_dict.get("size", "x")
                if isinstance(size, str) and "x" in size:
                    replacement = str(size.split("x")[1])
                elif isinstance(size, (list, tuple)) and len(size) >= 2:
                    replacement = str(size[1])

            elif key == "pprompt" and "prompt" in metadata_dict:
                text = str(metadata_dict.get("prompt", "")).replace("\n", " ")
                if len(parts) >= 2:
                    try:
                        text = text[: int(parts[1])]
                    except ValueError:
                        pass
                replacement = text.strip()

            elif key == "nprompt" and "negative_prompt" in metadata_dict:
                text = str(metadata_dict.get("negative_prompt", "")).replace("\n", " ")
                if len(parts) >= 2:
                    try:
                        text = text[: int(parts[1])]
                    except ValueError:
                        pass
                replacement = text.strip()

            elif key == "model":
                model_value = metadata_dict.get("checkpoint")
                if isinstance(model_value, (bytes, os.PathLike)):
                    model_value = str(model_value)

                if not isinstance(model_value, str) or not model_value:
                    model_name = "model_unavailable"
                else:
                    model_name = os.path.splitext(os.path.basename(model_value))[0]

                if len(parts) >= 2:
                    try:
                        model_name = model_name[: int(parts[1])]
                    except ValueError:
                        pass

                replacement = model_name

            elif key == "date":
                now = datetime.now()
                date_table = {
                    "yyyy": f"{now.year:04d}",
                    "yy": f"{now.year % 100:02d}",
                    "MM": f"{now.month:02d}",
                    "dd": f"{now.day:02d}",
                    "hh": f"{now.hour:02d}",
                    "mm": f"{now.minute:02d}",
                    "ss": f"{now.second:02d}",
                }

                if len(parts) >= 2:
                    date_format = parts[1]
                else:
                    date_format = "yyyyMMddhhmmss"

                for k, v in date_table.items():
                    date_format = date_format.replace(k, v)

                replacement = date_format

            if replacement is not None:
                filename = filename.replace(segment, self.sanitize_filename_component(replacement))

        return self.sanitize_filename_component(filename)

    def build_base_filename(self, filename, current_counter, add_counter_to_filename):
        """Build final base filename with optional counter."""
        if add_counter_to_filename:
            return f"{filename}_{current_counter:05d}"
        return filename

    # -------------------------------------------------------------------------
    # Sidecar / workflow helpers
    # -------------------------------------------------------------------------

    def get_workflow_data(self, extra_pnginfo):
        """Safely retrieve workflow data if present."""
        if not extra_pnginfo or not isinstance(extra_pnginfo, dict):
            return None
        return extra_pnginfo.get("workflow")

    def save_json_sidecar_file(self, image_path, metadata_dict, workflow_data=None):
        """Save metadata and optional workflow to a .json file next to the image."""
        sidecar_path = os.path.splitext(image_path)[0] + ".json"

        payload = {
            "metadata": metadata_dict or {},
            "workflow": workflow_data,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }

        try:
            with open(sidecar_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Could not save JSON sidecar '{sidecar_path}': {e}")

    # -------------------------------------------------------------------------
    # Image conversion / save helpers
    # -------------------------------------------------------------------------

    def tensor_to_pil(self, image):
        """Convert a ComfyUI image tensor to PIL."""
        img_array = image.cpu().numpy()
        img_array = np.clip(img_array * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)

    def normalize_images_input(self, images):
        """Normalize ComfyUI image input into a list of per-image tensors."""
        if isinstance(images, list):
            return images

        if hasattr(images, "shape"):
            if len(images.shape) == 3:
                return [images]
            return list(images)

        return [images]

    def save_png(self, img, file_path, metadata_text, workflow_data, embed_workflow):
        pnginfo = PngImagePlugin.PngInfo()

        if metadata_text:
            pnginfo.add_text("parameters", metadata_text)

        if embed_workflow and workflow_data is not None:
            try:
                pnginfo.add_text("workflow", json.dumps(workflow_data))
            except Exception as e:
                logger.warning(f"Could not serialize workflow for PNG metadata: {e}")

        img.save(
            file_path,
            format="PNG",
            compress_level=self.compress_level,
            pnginfo=pnginfo,
        )

    def save_jpeg(self, img, file_path, metadata_text, quality):
        save_kwargs = {
            "quality": quality,
            "optimize": True,
        }

        if metadata_text:
            try:
                exif_dict = {
                    "Exif": {
                        piexif.ExifIFD.UserComment: b"UNICODE\0" + metadata_text.encode("utf-16be")
                    }
                }
                save_kwargs["exif"] = piexif.dump(exif_dict)
            except Exception as e:
                logger.warning(f"Could not embed EXIF metadata into JPEG: {e}")

        img.save(file_path, format="JPEG", **save_kwargs)

    def save_webp(self, img, file_path, metadata_text, workflow_data, embed_workflow, quality, lossless_webp):
        save_kwargs = {
            "quality": quality,
            "lossless": lossless_webp,
            "method": 0,
        }

        try:
            exif_dict = {}

            if metadata_text:
                exif_dict["Exif"] = {
                    piexif.ExifIFD.UserComment: b"UNICODE\0" + metadata_text.encode("utf-16be")
                }

            if embed_workflow and workflow_data is not None:
                workflow_json = json.dumps(workflow_data)
                exif_dict["0th"] = {
                    piexif.ImageIFD.ImageDescription: "Workflow:" + workflow_json
                }

            if exif_dict:
                save_kwargs["exif"] = piexif.dump(exif_dict)
        except Exception as e:
            logger.warning(f"Could not embed EXIF metadata into WebP: {e}")

        img.save(file_path, format="WEBP", **save_kwargs)

    def save_images(
        self,
        images,
        filename_prefix,
        file_format,
        unique_id,
        prompt=None,
        extra_pnginfo=None,
        lossless_webp=False,
        quality=100,
        embed_workflow=False,
        save_json_sidecar=False,
        add_counter_to_filename=True,
    ):
        """Save one or more images and return ComfyUI result descriptors."""
        results = []

        metadata_dict = self.collect_metadata_dict(unique_id, prompt=prompt)
        metadata_text = self.format_metadata(metadata_dict)
        workflow_data = self.get_workflow_data(extra_pnginfo)
        filename_prefix = self.format_filename(filename_prefix, metadata_dict)

        full_output_folder, filename, counter, subfolder, _processed_prefix = folder_paths.get_save_image_path(
            filename_prefix,
            self.output_dir,
            images[0].shape[1],
            images[0].shape[0],
        )

        os.makedirs(full_output_folder, exist_ok=True)

        for i, image in enumerate(images):
            try:
                img = self.tensor_to_pil(image)
                current_counter = counter + i
                base_filename = self.build_base_filename(filename, current_counter, add_counter_to_filename)

                if file_format == "png":
                    file_name = f"{base_filename}.png"
                elif file_format == "jpeg":
                    file_name = f"{base_filename}.jpg"
                elif file_format == "webp":
                    file_name = f"{base_filename}.webp"
                else:
                    logger.warning(f"Unsupported file format '{file_format}', defaulting to PNG.")
                    file_name = f"{base_filename}.png"
                    file_format = "png"

                file_path = os.path.join(full_output_folder, file_name)

                if file_format == "png":
                    self.save_png(img, file_path, metadata_text, workflow_data, embed_workflow)
                elif file_format == "jpeg":
                    self.save_jpeg(img, file_path, metadata_text, quality)
                elif file_format == "webp":
                    self.save_webp(
                        img,
                        file_path,
                        metadata_text,
                        workflow_data,
                        embed_workflow,
                        quality,
                        lossless_webp,
                    )

                if save_json_sidecar:
                    self.save_json_sidecar_file(file_path, metadata_dict, workflow_data)

                results.append(
                    {
                        "filename": file_name,
                        "subfolder": subfolder,
                        "type": self.type,
                    }
                )

            except Exception as e:
                logger.error(f"Error saving image index {i}: {e}")

        return results

    # -------------------------------------------------------------------------
    # Comfy entry point
    # -------------------------------------------------------------------------

    def process_image(
        self,
        images,
        id,
        filename_prefix="ComfyUI",
        file_format="png",
        prompt=None,
        extra_pnginfo=None,
        lossless_webp=False,
        quality=100,
        embed_workflow=False,
        save_json_sidecar=False,
        add_counter_to_filename=True,
    ):
        """Save final image(s) and pass the images through."""
        os.makedirs(self.output_dir, exist_ok=True)

        normalized_images = self.normalize_images_input(images)

        self.save_images(
            images=normalized_images,
            filename_prefix=filename_prefix,
            file_format=file_format,
            unique_id=id,
            prompt=prompt,
            extra_pnginfo=extra_pnginfo,
            lossless_webp=lossless_webp,
            quality=quality,
            embed_workflow=embed_workflow,
            save_json_sidecar=save_json_sidecar,
            add_counter_to_filename=add_counter_to_filename,
        )

        return (images,)