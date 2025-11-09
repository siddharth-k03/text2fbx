"""
Training Pipeline for Medical Text-to-Image
Fine-tune Stable Diffusion on medical datasets with text descriptions
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers import StableDiffusionPipeline, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)


class MedicalImageTextDataset(Dataset):
    """
    Dataset pairing medical 3D models with text descriptions
    Renders views from 3D models for training
    """
    
    def __init__(
        self,
        data_dir: str,
        descriptions_file: str,
        transform=None,
        image_size: int = 512
    ):
        """
        Args:
            data_dir: Directory containing images/renders
            descriptions_file: JSON file with image->text mappings
            transform: Optional transforms
            image_size: Target image size
        """
        
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.transform = transform
        
        # Load descriptions
        with open(descriptions_file) as f:
            self.descriptions = json.load(f)
        
        # Build dataset
        self.samples = []
        for image_path, desc in self.descriptions.items():
            full_path = self.data_dir / image_path
            if full_path.exists():
                self.samples.append({
                    'image_path': full_path,
                    'description': desc
                })
        
        logger.info(f"Loaded {len(self.samples)} training samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        image = image.resize((self.image_size, self.image_size))
        
        # Convert to tensor
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC -> CHW
        
        # Normalize to [-1, 1]
        image = (image - 0.5) / 0.5
        
        return {
            'image': image,
            'description': sample['description']
        }


class MedicalTextToImageTrainer:
    """
    Trainer for fine-tuning Stable Diffusion on medical images
    """
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-2-1",
        device: str = None,
        output_dir: str = "checkpoints/medical_text_to_image"
    ):
        """
        Initialize trainer
        
        Args:
            model_id: Base Stable Diffusion model
            device: Device to use
            output_dir: Where to save checkpoints
        """
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initializing trainer on {device}")
        
        # Load base model components
        logger.info(f"Loading base model: {model_id}")
        pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32  # Use float32 for training
        )
        
        self.unet = pipeline.unet.to(device)
        self.vae = pipeline.vae.to(device)
        self.text_encoder = pipeline.text_encoder.to(device)
        self.tokenizer = pipeline.tokenizer
        
        # Noise scheduler for training
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            model_id,
            subfolder="scheduler"
        )
        
        # Freeze VAE (only train UNet and optionally text encoder)
        self.vae.requires_grad_(False)
        
        logger.info("✓ Trainer initialized")
    
    def prepare_optimizer(
        self,
        learning_rate: float = 1e-5,
        train_text_encoder: bool = False
    ):
        """
        Prepare optimizer for training
        
        Args:
            learning_rate: Learning rate
            train_text_encoder: Whether to fine-tune text encoder
        """
        
        # Parameters to optimize
        params_to_optimize = list(self.unet.parameters())
        
        if train_text_encoder:
            params_to_optimize += list(self.text_encoder.parameters())
            logger.info("Training UNet + Text Encoder")
        else:
            self.text_encoder.requires_grad_(False)
            logger.info("Training UNet only (Text Encoder frozen)")
        
        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01
        )
        
        logger.info(f"Optimizer ready (lr={learning_rate})")
    
    def train(
        self,
        dataset: Dataset,
        num_epochs: int = 10,
        batch_size: int = 4,
        learning_rate: float = 1e-5,
        train_text_encoder: bool = False,
        save_every: int = 1,
        gradient_accumulation_steps: int = 1
    ):
        """
        Train the model
        
        Args:
            dataset: Training dataset
            num_epochs: Number of epochs
            batch_size: Batch size
            learning_rate: Learning rate
            train_text_encoder: Fine-tune text encoder
            save_every: Save checkpoint every N epochs
            gradient_accumulation_steps: Accumulate gradients
        """
        
        logger.info(f"\n{'='*70}")
        logger.info("STARTING TRAINING")
        logger.info(f"{'='*70}")
        logger.info(f"Dataset size: {len(dataset)}")
        logger.info(f"Epochs: {num_epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Learning rate: {learning_rate}")
        logger.info(f"{'='*70}\n")
        
        # Prepare optimizer
        self.prepare_optimizer(learning_rate, train_text_encoder)
        
        # DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 for MPS compatibility
        )
        
        # Training loop
        self.unet.train()
        if train_text_encoder:
            self.text_encoder.train()
        
        global_step = 0
        
        for epoch in range(num_epochs):
            logger.info(f"\n{'='*70}")
            logger.info(f"EPOCH {epoch + 1}/{num_epochs}")
            logger.info(f"{'='*70}")
            
            epoch_loss = 0.0
            
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
            
            for step, batch in enumerate(progress_bar):
                # Move to device
                images = batch['image'].to(self.device)
                descriptions = batch['description']
                
                # Encode text
                text_inputs = self.tokenizer(
                    descriptions,
                    padding="max_length",
                    max_length=77,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)
                
                with torch.no_grad() if not train_text_encoder else torch.enable_grad():
                    text_embeddings = self.text_encoder(**text_inputs)[0]
                
                # Encode images to latent space
                with torch.no_grad():
                    latents = self.vae.encode(images).latent_dist.sample()
                    latents = latents * 0.18215  # Scaling factor
                
                # Sample noise
                noise = torch.randn_like(latents)
                
                # Sample timestep
                timesteps = torch.randint(
                    0,
                    self.noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=self.device
                ).long()
                
                # Add noise to latents
                noisy_latents = self.noise_scheduler.add_noise(
                    latents,
                    noise,
                    timesteps
                )
                
                # Predict noise
                noise_pred = self.unet(
                    noisy_latents,
                    timesteps,
                    text_embeddings
                ).sample
                
                # Compute loss
                loss = F.mse_loss(noise_pred, noise, reduction="mean")
                
                # Backward pass
                loss = loss / gradient_accumulation_steps
                loss.backward()
                
                # Update weights
                if (step + 1) % gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    global_step += 1
                
                # Track loss
                epoch_loss += loss.item() * gradient_accumulation_steps
                
                # Update progress bar
                progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            # Epoch summary
            avg_epoch_loss = epoch_loss / len(dataloader)
            logger.info(f"\nEpoch {epoch+1} complete - Avg Loss: {avg_epoch_loss:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch+1}.pt"
                self.save_checkpoint(checkpoint_path, epoch+1, avg_epoch_loss)
        
        logger.info(f"\n{'='*70}")
        logger.info("TRAINING COMPLETE")
        logger.info(f"{'='*70}\n")
        
        # Save final model
        final_path = self.output_dir / "final_model.pt"
        self.save_checkpoint(final_path, num_epochs, avg_epoch_loss)
    
    def save_checkpoint(self, path: Path, epoch: int, loss: float):
        """Save training checkpoint"""
        
        checkpoint = {
            'epoch': epoch,
            'loss': loss,
            'unet': self.unet.state_dict(),
            'text_encoder': self.text_encoder.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }
        
        torch.save(checkpoint, path)
        logger.info(f"✓ Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: Path):
        """Load training checkpoint"""
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.unet.load_state_dict(checkpoint['unet'])
        self.text_encoder.load_state_dict(checkpoint['text_encoder'])
        
        if hasattr(self, 'optimizer'):
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        
        logger.info(f"✓ Loaded checkpoint from {path}")
        logger.info(f"  Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.4f}")
        
        return checkpoint


def create_training_dataset_from_meshes(
    mesh_dataset_path: str,
    output_image_dir: str,
    descriptions_output: str,
    num_views_per_mesh: int = 4
):
    """
    Helper function to create training dataset from 3D meshes
    Renders multiple views and creates text descriptions
    
    Args:
        mesh_dataset_path: Path to medical dataset (from loader)
        output_image_dir: Where to save rendered images
        descriptions_output: Where to save descriptions JSON
        num_views_per_mesh: Number of views to render per mesh
    """
    
    from src.data.medical_dataset_loader import MedicalDatasetLoader
    
    logger.info("Creating training dataset from 3D meshes...")
    
    # Load meshes
    loader = MedicalDatasetLoader()
    meshes = loader.load_shapenet_medical(category='heart', max_samples=100)
    
    if not meshes:
        logger.warning("No meshes found. Please add medical datasets first.")
        return
    
    # TODO: Implement mesh rendering to images
    # This would use a rendering library like PyRender or Trimesh
    # For now, this is a placeholder
    
    logger.info(f"Would render {len(meshes)} meshes with {num_views_per_mesh} views each")
    logger.info("Rendering not implemented yet - use existing medical images")
    
    # Placeholder descriptions
    descriptions = {}
    for i, mesh_data in enumerate(meshes):
        category = mesh_data['category']
        for v in range(num_views_per_mesh):
            image_name = f"{category}_{i:04d}_view{v}.png"
            descriptions[image_name] = f"medical illustration of {category}, anatomically accurate"
    
    # Save descriptions
    with open(descriptions_output, 'w') as f:
        json.dump(descriptions, f, indent=2)
    
    logger.info(f"✓ Created {len(descriptions)} training samples")
    logger.info(f"✓ Descriptions saved to {descriptions_output}")


if __name__ == "__main__":
    print("Medical Text-to-Image Trainer")
    print("\nThis module provides training functionality.")
    print("See documentation for usage examples.")
