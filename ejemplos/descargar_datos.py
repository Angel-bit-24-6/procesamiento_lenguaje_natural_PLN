
import nltk
import ssl

def descargar_recursos_nltk():
    """
    Descarga los recursos necesarios de NLTK ('stopwords' y 'punkt').
    Intenta deshabilitar la verificación SSL si falla la descarga estándar,
    lo cual es un problema común en algunas redes.
    """
    recursos = ['stopwords', 'punkt']
    print("Iniciando la descarga de recursos de NLTK...")
    
    try:
        # Intento de descarga estándar
        for recurso in recursos:
            print(f"Descargando '{recurso}'...")
            nltk.download(recurso)
        print("\nRecursos de NLTK descargados exitosamente.")
        return
    except Exception as e:
        print(f"\nLa descarga estándar falló: {e}")
        print("Intentando una descarga alternativa (deshabilitando la verificación SSL)...")

    # Intento alternativo deshabilitando la verificación SSL
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass  # Si no existe, no podemos hacer nada.
    else:
        ssl._create_default_https_context = _create_unverified_https_context

    try:
        for recurso in recursos:
            print(f"Descargando '{recurso}' (sin verificación SSL)...")
            nltk.download(recurso)
        print("\nRecursos de NLTK descargados exitosamente con el método alternativo.")
    except Exception as e:
        print(f"\nLa descarga alternativa también falló: {e}")
        print("\nNo se pudieron descargar los recursos. Por favor, revisa tu conexión a internet,")
        print("configuración de firewall o si necesitas un proxy.")

if __name__ == "__main__":
    descargar_recursos_nltk()
    print("\nProceso de descarga finalizado.")
