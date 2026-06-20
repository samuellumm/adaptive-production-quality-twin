# Adaptive Production Quality Twin

This project is a compact industrial data-science prototype for adaptive production quality prediction.

It demonstrates how production process data can be generated, stored, analyzed, and used to train a machine-learning model for defect prediction. The project connects mechanical engineering process understanding with software development, databases, machine learning, visualization, and digital production systems.

## Motivation

Modern production systems increasingly rely on connected machines, sensor data, digital twins, machine learning, and adaptive decision support. This project was built to explore how process data can be transformed into useful production-quality insights.

## Features

- Synthetic CNC production data generation
- SQLite database storage using SQLAlchemy
- Machine-learning-based defect prediction
- Streamlit dashboard for production monitoring
- Process data exploration
- Model performance evaluation
- Feature importance visualization
- Digital-twin-style parameter simulation
- Rule-based expert recommendations for process improvement

## Tech Stack

- Python
- pandas
- numpy
- scikit-learn
- SQLAlchemy
- SQLite
- Streamlit
- Plotly
- joblib

## Project Architecture

```text
production data
    ↓
SQLite database
    ↓
ML training pipeline
    ↓
quality prediction model
    ↓
Streamlit dashboard
    ↓
digital twin simulation + expert recommendations