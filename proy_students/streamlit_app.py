import streamlit as st
import mlflow.pyfunc
import pandas as pd

# Configuración de la página
st.set_page_config(page_title="Predicción de Estudiantes", page_icon="🎓", layout="centered")

st.title("🎓 Sistema de Predicción de Estudiantes")
st.write("Ingresar los datos del estudiante para evaluar su estado de aprobación.")

# 1. CONFIGURACIÓN Y CARGA DEL MODELO MLFLOW
# Configura la URI de tu servidor MLflow (local o remoto)
#MLFLOW_TRACKING_URI = "http://localhost:5000"
#http://127.0.0.1:9090/#/models/arboles02 

MLFLOW_TRACKING_URI = "http://127.0.0.1:9090" 
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Ruta del modelo. 
# Reemplaza "modelo_estudiantes" por el nombre exacto de tu modelo en MLflow.
#MODEL_URI = "models:/modelo_estudiantes/1" 

MODEL_URI = "models:/arboles02/1" 

@st.cache_resource
def load_mlflow_model(uri):
    """Cargar el modelo de MLflow una sola vez y lo mantiene en caché."""
    try:
        return mlflow.pyfunc.load_model(uri)
    except Exception as e:
        st.error(f"Error al conectar con MLflow: {e}")
        return None

# Intentar cargar el modelo
model = load_mlflow_model(MODEL_URI)


# 2. INTERFAZ DE USUARIO / FORMULARIO

if model is not None:
    st.success("✅ Conexión exitosa con MLflow")
    
    with st.form("formulario_estudiante"):
        st.subheader("📋 Datos Académicos y Personales")
        
        # Distribución en dos columnas para mejor diseño visual
        col1, col2 = st.columns(2)
        
        with col1:
            # Carreras (Modifica la lista con las opciones reales de tu dataset)
            carrera = st.selectbox(
                "Carrera", 
                options=["Ingeniería", "Medicina", "Derecho", "Administración", "Psicología"]
            )
            
            modalidad = st.selectbox(
                "Modalidad", 
                options=["Presencial", "Virtual", "Semipresencial"]
            )
            
            beca = st.selectbox(
                "¿Tiene Beca?", 
                options=["Sí", "No"]
            )
            
            edad = st.number_input(
                "Edad", 
                min_value=15, 
                max_value=100, 
                value=20, 
                step=1
            )
            
        with col2:
            promedio = st.number_input(
                "Promedio Académico", 
                min_value=0.0, 
                max_value=10.0,  # Ajusta el máximo según tu escala (e.g., 100.0)
                value=7.5, 
                step=0.1
            )
            
            asistencias = st.slider(
                "Porcentaje de Asistencias (%)", 
                min_value=0, 
                max_value=100, 
                value=85
            )

        # Botón de envío del formulario
        submit_button = st.form_submit_button(label="🔮 Predecir Aprobación")

   
    # 3. PROCESAMIENTO Y PREDICCIÓN
    if submit_button:
        # Mapeo de variables categóricas (Ajusta esto si tu modelo espera números/LabelEncoding)
        # Si tu pipeline de MLflow ya incluye el preprocesamiento (OneHotEncoder/TargetEncoder), 
        
        datos_entrada = pd.DataFrame([{
            "carrera": carrera,
            "modalidad": modalidad,
            "beca": beca,
            "edad": int(edad),
            "promedio": float(promedio),
            "asistencias": int(asistencias)
        }])
        
        # Mostrar los datos que se van a enviar para verificación técnica
        with st.expander("Ver estructura de datos enviada al modelo"):
            st.dataframe(datos_entrada)
        
        # Ejecutar la predicción
        try:
            prediccion = model.predict(datos_entrada)
            
            st.subheader("Resultado del Análisis:")
            
            # Formatear la respuesta según lo que devuelva tu modelo (0/1, False/True, o texto)
            resultado = prediccion[0]
            
            if resultado in [1, True, "Aprobado"]:
                st.balloons()
                st.success(f" Estado Predicho: APROBADO** (Resultado: {resultado})")
            else:
                st.error(f" Estado Predicho: REPROBADO** (Resultado: {resultado})")
                
        except Exception as e:
            st.error(f"Error al procesar la predicción en el modelo: {e}")
            st.info("💡 Consejo: Verifica si el modelo espera valores numéricos codificados en las variables de texto.")
else:
    st.warning("⚠️ No se pudo inicializar la aplicación porque el servidor de MLflow no responde o la ruta del modelo es incorrecta.")
