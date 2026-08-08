const imageInput = document.getElementById("image-input");
const imagePreview = document.getElementById("image-preview");
const previewContainer = document.getElementById("preview-container");

const classifyButton = document.getElementById("classify-button");

const resultCard = document.getElementById("result-card");
const predictionElement = document.getElementById("prediction");
const confidenceElement = document.getElementById("confidence");
const probabilitiesElement = document.getElementById("probabilities");


imageInput.addEventListener("change", () => {

    const file = imageInput.files[0];

    if (!file) {
        classifyButton.disabled = true;
        previewContainer.style.display = "none";
        return;
    }

    const imageUrl = URL.createObjectURL(file);

    imagePreview.src = imageUrl;
    previewContainer.style.display = "flex";

    classifyButton.disabled = false;

    resultCard.style.display = "none";
});


classifyButton.addEventListener("click", async () => {

    const file = imageInput.files[0];

    if (!file) {
        return;
    }

    classifyButton.disabled = true;
    classifyButton.textContent = "Classifying...";

    const formData = new FormData();

    formData.append("file", file);

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error("Prediction request failed.");
        }

        const data = await response.json();

        predictionElement.textContent = data.prediction;

        confidenceElement.textContent =
            `${(data.confidence * 100).toFixed(2)}% confidence`;

        probabilitiesElement.innerHTML = "";

        const sortedProbabilities =
            Object.entries(data.probabilities)
                .sort((a, b) => b[1] - a[1]);

        for (const [className, probability] of sortedProbabilities) {

            const percentage = (probability * 100).toFixed(2);

            const row = document.createElement("div");

            row.className = "probability-row";

            row.innerHTML = `
                <div class="probability-label">
                    <span class="probability-name">${className}</span>
                    <span>${percentage}%</span>
                </div>

                <div class="probability-bar">
                    <div
                        class="probability-fill"
                        style="width: ${percentage}%"
                    ></div>
                </div>
            `;

            probabilitiesElement.appendChild(row);
        }

        resultCard.style.display = "block";

    } catch (error) {

        alert(
            "Unable to classify the image. Please try again."
        );

        console.error(error);

    } finally {

        classifyButton.disabled = false;
        classifyButton.textContent = "Classify Waste";
    }
});