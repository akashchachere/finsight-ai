FROM python:3.12-slim
WORKDIR /app
COPY dashboards/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY dashboards ./dashboards
ENV FINSIGHT_API_URL=http://api:8000
EXPOSE 8501
CMD ["streamlit", "run", "dashboards/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
