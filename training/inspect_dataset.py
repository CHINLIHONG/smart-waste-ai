from torchvision.datasets import ImageFolder
from torchvision import transforms

dataset = ImageFolder("training/datasets/trashnet")

print(f"Total images : {len(dataset)}")
print(f"Classes      : {dataset.classes}")
print(f"Num classes  : {len(dataset.classes)}")
print(f"Mapping      : {dataset.class_to_idx}")

image, label = dataset[0]

print(type(image))
print(image.size)
print(label)

transform = transforms.ToTensor()

tensor = transform(image)

print(type(tensor))
print(tensor.shape)
print(tensor.dtype)
print(tensor.min())
print(tensor.max())

print(tensor)