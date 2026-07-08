from torchvision.datasets import ImageFolder
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = ImageFolder(
    "training/datasets/trashnet",
    transform=transform
)

image, label = dataset[0]

print(image.shape)
print(label)