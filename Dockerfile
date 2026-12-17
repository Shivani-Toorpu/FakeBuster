FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home streamlit
COPY *.py ./
COPY .streamlit/config.toml ./.streamlit/
COPY static/release.txt ./static/
COPY ui/*.py ui/*.css ui/*.html ui/*.png ./ui/
USER streamlit
EXPOSE 8501
HEALTHCHECK --start-period=15s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health',timeout=3)"
CMD ["python","-m","streamlit","run","news_validator.py","--server.address=0.0.0.0","--server.headless=true"]
