\# LeadIQ – AI Lead Scoring \& Customer Intelligence System



An AI-powered lead scoring and customer intelligence application built using Python, Machine Learning, and Streamlit.



\## Project Overview



LeadIQ is a machine learning-based application that analyzes customer information and predicts the likelihood of conversion. It assigns a conversion probability score to help prioritize potential leads and support data-driven decision-making.



\*\*Note:\*\* This project uses the UCI Bank Marketing dataset as a prototype. It demonstrates lead-scoring concepts and is not trained on actual Demandbase customer data.



\## Key Features



\- Data preprocessing and exploratory data analysis.

\- Logistic Regression and Random Forest model training.

\- Class imbalance handling.

\- Model evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC.

\- Optimized classification threshold.

\- AI-based lead scoring with conversion probability.

\- Customer intelligence and demographic analysis.

\- Interactive Streamlit dashboard.

\- Lead conversion recommendations.



\## Technologies Used



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Streamlit

\- Plotly

\- Matplotlib and Seaborn

\- Joblib



\## Project Structure



```text

LeadIQ/

├── Src/

│   ├── download\_data.py

│   ├── inspect\_data.py

│   ├── eda\_visualization.py

│   ├── prepare\_data.py

│   ├── train\_model.py

│   └── optimize\_model.py

├── data/

│   ├── raw/

│   └── processed/

├── models/

├── app.py

├── requirements.txt

└── README.md

```



\## Installation and Setup



1\. Clone the repository:



```bash

git clone https://github.com/nandaniyadav261/LeadIQ-AI-Lead-Scoring.git

```



2\. Navigate to the project directory:



```bash

cd LeadIQ-AI-Lead-Scoring

```



3\. Create a virtual environment:



```bash

python -m venv venv

```



4\. Activate the environment on Windows:



```bash

venv\\Scripts\\activate

```



5\. Install dependencies:



```bash

pip install -r requirements.txt

```



6\. Run the application:



```bash

streamlit run app.py

```



\## Machine Learning Models



Two classification algorithms are explored:



\- Logistic Regression

\- Random Forest Classifier



The optimized Logistic Regression model is used for lead scoring in the dashboard.



Model evaluation considers multiple metrics because the dataset has an imbalanced target distribution.



\## Dataset



UCI Bank Marketing Dataset.



Source: https://archive.ics.uci.edu/dataset/222/bank+marketing



\## Future Enhancements



\- Integration with real B2B lead datasets.

\- Advanced feature engineering.

\- Model explainability using SHAP.

\- CRM integration.

\- Automated lead prioritization.



\## Author



Nandani Yadav



GitHub: https://github.com/nandaniyadav261



\---



\*\*LeadIQ – Turning Customer Data into Intelligent Lead Prioritization.\*\*

## Dashboard Preview

![LeadIQ Dashboard](Screenshot/dashboard.png)
