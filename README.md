# ScamGuard AI

## Overview

ScamGuard AI is an intelligent cybersecurity platform designed to detect phishing URLs, scam messages, and fraudulent phone numbers using Machine Learning and real-time threat analysis.

The system helps users identify potential cyber threats before they become victims of online fraud. It combines AI-based detection, database verification, and cybersecurity awareness features into a single user-friendly web application.

## Features

### URL Scam Detection

* Detects phishing and malicious URLs
* Machine Learning based URL analysis
* Trusted domain verification
* Lookalike domain detection

### Scam Message Detection

* AI-powered SMS and message analysis
* Detects phishing messages and social engineering attempts
* Scam probability scoring

### Phone Number Verification

* Checks phone numbers against scam databases
* Blacklist verification

### ScamGuard AI Assistant

* Built-in cybersecurity chatbot
* Scam awareness guidance
* Security recommendations

### Cybercrime Reporting

* Direct access to official cybercrime reporting resources
* Emergency cyber fraud helpline integration

### Real-Time Risk Analysis

* Risk scoring system
* Threat level visualization
* Detailed explanation of detection results

---

## Technologies Used

### Backend

* Python
* Flask
* Flask-CORS
* MySQL

### Machine Learning

* Scikit-Learn
* Logistic Regression
* Random Forest
* TF-IDF Vectorization
* Joblib

### Data Processing

* Pandas
* NumPy

### Frontend

* HTML5
* CSS3
* JavaScript

---

## Project Structure

```text
ScamGuard-AI/
│
├── app.py
├── index.html
├── requirements.txt
├── README.md
├── .gitignore
│
├── ml/
│   └── models/
│
├── database/
│   └── scamguard.sql
│
└── assets/
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/azarabdul2006/ScamGuard-AI.git
cd ScamGuard-AI
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Virtual Environment

#### Windows

```bash
.venv\Scripts\activate
```

#### Linux / macOS

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Database Configuration

Create a MySQL database:

```sql
CREATE DATABASE scamguard;
```

Update database credentials inside:

```python
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "YOUR_PASSWORD",
    "database": "scamguard"
}
```

---

## Run Application

```bash
python app.py
```

Open:

```text
http://localhost:5000
```

---

## Machine Learning Features

### Message Classification

* TF-IDF Vectorization
* Logistic Regression
* Scam Probability Analysis

### URL Classification

* URL Feature Extraction
* Random Forest Classification
* Phishing Detection

---

## Cybersecurity Benefits

* Prevents phishing attacks
* Detects fraudulent messages
* Helps users identify scam websites
* Promotes cyber awareness
* Provides guidance for reporting cybercrime

---

## Future Enhancements

* Browser Extension
* Mobile Application
* Real-Time Threat Intelligence
* QR Code Scam Detection
* Email Phishing Analysis
* Multi-Language Support

---

## Author

### Abdul Kani

* 🔐 Cybersecurity Enthusiast
* 🏴‍☠️ CTF Player
* 🐞 Bug Bounty Learner
* 💻 Python Developer
* 📹 Founder of Cybernex

---

## License

This project is licensed under the MIT License.

---

## Disclaimer

This project is developed for educational, research, and cybersecurity awareness purposes. Detection results should be considered advisory and not a replacement for professional security analysis.
