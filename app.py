from flask import Flask, request, jsonify, render_template, send_from_directory, url_for
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)

# Set up folders for static files
UPLOAD_FOLDER = "static/uploads"
IMAGES_FOLDER = "static/images"
CSS_FOLDER = "static/styles"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure required directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGES_FOLDER, exist_ok=True)
os.makedirs(CSS_FOLDER, exist_ok=True)

uploaded_df = None

# Serve static files correctly
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

@app.route('/')
def index():
    return render_template("INDEXX.html")


@app.route('/upload')
def upload():
    return render_template("index.html")


@app.route('/upload', methods=['POST'])
def upload_csv():
    global uploaded_df
    file = request.files.get('csvFile')
    
    if file:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)  # Save file for reference if needed
        uploaded_df = pd.read_csv(file_path)
        return jsonify({"filename": file.filename, "columns": uploaded_df.columns.tolist()})
    
    return jsonify({"error": "File upload failed"})

@app.route('/selection')
def selection_page():
    return render_template("newSelection.html")

@app.route('/plot', methods=['POST'])
def generate_plot():
    global uploaded_df
    if uploaded_df is None:
        return jsonify({"error": "No dataset uploaded"})
    
    data = request.json
    x_col, y_col, plot_type = data['x'], data.get('y'), data['plot']
    img_filename = "plot.png"
    img_path = os.path.join(IMAGES_FOLDER, img_filename)
    
    plt.figure(figsize=(8, 6))
    
    if plot_type == "Linear Regression":
        model = LinearRegression()
        model.fit(uploaded_df[[x_col]], uploaded_df[y_col])
        predictions = model.predict(uploaded_df[[x_col]])
        sns.scatterplot(x=uploaded_df[x_col], y=uploaded_df[y_col])
        plt.plot(uploaded_df[x_col], predictions, color='red')
    elif plot_type == "Logistic Regression":
        model = LogisticRegression()
        model.fit(uploaded_df[[x_col]], uploaded_df[y_col])
        predictions = model.predict(uploaded_df[[x_col]])
        sns.scatterplot(x=uploaded_df[x_col], y=uploaded_df[y_col], hue=predictions)
    elif plot_type == "Histogram":
        sns.histplot(uploaded_df[x_col], bins=20, kde=True)
    elif plot_type == "Line Plot":
        sns.lineplot(x=uploaded_df[x_col], y=uploaded_df[y_col])
    elif plot_type == "Bar Plot":
        sns.barplot(x=uploaded_df[x_col], y=uploaded_df[y_col])
    elif plot_type == "Scatter Plot":
        sns.scatterplot(x=uploaded_df[x_col], y=uploaded_df[y_col])
    elif plot_type == "Box Plot":
        sns.boxplot(x=uploaded_df[x_col], y=uploaded_df[y_col])
    elif plot_type == "Pair Plot":
        sns.pairplot(uploaded_df[[x_col, y_col]])
    elif plot_type == "Joint Plot":
        sns.jointplot(x=uploaded_df[x_col], y=uploaded_df[y_col], kind='scatter')
    elif plot_type == "Count Plot":
        sns.countplot(x=uploaded_df[x_col])
    elif plot_type == "Stem Plot":
        plt.stem(uploaded_df[x_col], uploaded_df[y_col])
    elif plot_type == "SVM (Support Vector Machine)":
        model = SVC()
        model.fit(uploaded_df[[x_col]], uploaded_df[y_col])
        predictions = model.predict(uploaded_df[[x_col]])
        sns.scatterplot(x=uploaded_df[x_col], y=uploaded_df[y_col], hue=predictions)
    elif plot_type == "KNN (K-Nearest Neighbors)":
        model = KNeighborsClassifier(n_neighbors=3)
        model.fit(uploaded_df[[x_col]], uploaded_df[y_col])
        predictions = model.predict(uploaded_df[[x_col]])
        sns.scatterplot(x=uploaded_df[x_col], y=uploaded_df[y_col], hue=predictions)
    
    plt.savefig(img_path)
    plt.close()
    return jsonify({"image_url": url_for('serve_static', filename=f'images/{img_filename}')})

if __name__ == '__main__':
    app.run(debug=True)



