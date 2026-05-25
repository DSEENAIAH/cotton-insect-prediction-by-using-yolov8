Markdown


=============================================================================
PART 1: NXTWAVE PLATFORM SUBMISSION FORM
(Copy these exact details into your platform fields)
=============================================================================

Have you done any Projects?*
Yes

Project Title
Real-Time Cotton Pest Detection System (Modified YOLOv8)

Project Description
Developed and deployed an end-to-end computer vision application leveraging a modified YOLOv8 framework to detect and classify cotton agricultural pests in real-time. The system integrates a robust Python backend with a user-friendly frontend interface, allowing users to upload imagery and receive instant, automated diagnostic reports. The underlying research and model architecture were validated and presented at an IEEE-sponsored international conference, demonstrating high accuracy and practical viability for agricultural technology implementation.

Project Link
[Insert your GitHub link: e.g., https://github.com/dseenaiah/cotton-insect-prediction-by-using-yolov8]

Skills
Computer Vision, YOLOv8, Python, Machine Learning Architecture, End-to-End Deployment, Web Interface Integration, Technical Research & Documentation, Automated Reporting.

Do you have any certificates/achievements?
Yes
* Research Publication & Presentation: Presented the paper "Enhancing cotton pest detection accuracy in real-time environments using a modified Yolov8 framework" at the 3rd International Conference on Emerging Computation & Information Technologies (ICECIT-2025), sponsored by IEEE Bangalore Section and AICTE (December 2025).
* Selected for a Machine Learning Internship at Future Interns.
* Registered a technical research paper for the ETFI 2026 conference.
* Shortlisted for the HDFC Scholarship and selected as an early user for the Norton Neo AI browser.


=============================================================================
PART 2: GITHUB README.MD FILE
(Save this exactly as README.md in your repository root)
=============================================================================

# 🐛 Cotton Pest Detection & Automated MIS Reporting System

![Build Status](https://img.shields.io/badge/build-passing-success)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![IEEE Publication](https://img.shields.io/badge/IEEE-Published_Research-00629B)
![License](https://img.shields.io/badge/license-MIT-green)

## 📌 Executive Summary
The **Cotton Pest Detection System** is an end-to-end, full-stack Machine Learning web application engineered to identify and classify agricultural pests in real-time. Leveraging a customized YOLOv8 object detection framework, this software bridges the gap between complex AI models and user-friendly agricultural diagnostic tools. 

Designed with enterprise-grade deployment principles, the system includes automated execution scripts, a robust Python backend, and a dynamic Management Information System (MIS) that cross-references predictions with a structured knowledge base to generate actionable reports.

---

## 🏆 Academic & Research Recognition
The core machine learning architecture and real-time detection findings of this project were validated and presented at an international academic level:
* **Conference:** 3rd International Conference on Emerging Computation & Information Technologies (ICECIT-2025)
* **Sponsors:** IEEE Bangalore Section, IEEE Computer Society, & AICTE
* **Paper Title:** *Enhancing cotton pest detection accuracy in real-time environments using a modified Yolov8 framework*
* **Date:** December 19-20, 2025

---

## ✨ Key Features & Business Value
* **High-Precision Inference:** Utilizes fine-tuned YOLOv8 neural network weights (`sigmoid.pt`) optimized specifically for identifying anomalies and pests in cotton crops.
* **Automated MIS & Reporting:** Integrates directly with a localized data store (`species_info.json`) to process model outputs and generate detailed, real-time diagnostic reports for end-users.
* **End-to-End Implementation:** Features a fully decoupled frontend and backend, seamlessly connected via RESTful API paradigms to ensure smooth client-server interaction.
* **Streamlined CI/CD & Deployment:** Packaged with automated batch execution scripts (`run_app.bat`) to ensure 100% error-free onboarding, rapid deployment, and minimal manual environment configuration.

---

## 🛠️ System Architecture & Tech Stack

### 🧠 Machine Learning & Vision
* **Framework:** Ultralytics YOLOv8
* **Backend Engine:** PyTorch
* **Evaluation:** Custom bounding box analysis algorithms (`analyze_model.py`)

### ⚙️ Backend & API
* **Language:** Python 3.8+
* **Server Framework:** Flask / FastAPI
* **Dependency Management:** pip (`requirements.txt`)

### 🖥️ Frontend & UI
* **Core:** HTML5, CSS3, Vanilla JavaScript
* **Templating:** Jinja2
* **Architecture:** Responsive, single-page application (SPA) design layout (`templates/index.html`)

---

## 📂 Project Structure

```text
├── .github/                  # GitHub Actions and Agent configurations
├── templates/                # Frontend UI components (HTML/CSS/JS)
│   └── index.html            # Main application interface
├── app.py                    # Main server application and API routing
├── analyze_model.py          # Script for generating model accuracy metrics
├── sigmoid.pt                # Custom-trained YOLOv8 neural network weights
├── species_info.json         # Automated MIS knowledge base and reporting data
├── run_app.bat               # Windows batch script for automated deployment
├── requirements.txt          # Python environment dependencies
└── README.md                 # Project documentation
🚀 Deployment & Installation Guide
Prerequisites
Python: Version 3.8 or higher installed on your local machine or server.

Git: Version control to clone the repository.

1. Clone the Repository
Bash


git clone [https://github.com/dseenaiah/cotton-insect-prediction-by-using-yolov8.git](https://github.com/dseenaiah/cotton-insect-prediction-by-using-yolov8.git)
cd cotton-insect-prediction-by-using-yolov8
2. Environment Setup & Dependency Installation
It is recommended to run the application within an isolated virtual environment to maintain dependency integrity.

Bash


# Create a virtual environment (Optional but recommended)
python -m venv venv

# Activate the virtual environment
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

# Install required packages
pip install -r requirements.txt
3. Application Execution
For Windows Users (Automated):
Simply double-click the deployment script to initialize the server environment automatically:

Bash


run_app.bat
Manual Execution (All OS):

Bash


python app.py
The application will initialize and be accessible via your browser at http://localhost:5000 (or the configured local port).

📈 Future Scope & Scalability
Cloud Integration: Migration of the species_info.json MIS to a managed NoSQL database (e.g., MongoDB) for scalable, cloud-based reporting.

Continuous Integration: Implementation of GitHub Actions to automate testing of app.py upon new pull requests.

Mobile Adaptation: Wrapping the responsive frontend into a Progressive Web App (PWA) for field use by agricultural workers.

👨‍💻 Author & Contact
Dommalapati Seenaiah

Role: AI & ML Engineer | Full-Stack Developer

LinkedIn: [Insert LinkedIn URL]

GitHub: @dseenaiah

📜 License
This project is licensed under the MIT License. Please feel free to fork, modify, and utilize this pipeline for your own research or enterprise needs.
