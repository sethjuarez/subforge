use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub fn resolve_model(model: &str) -> Result<PathBuf> {
    if model.contains("://") {
        bail!(
            "model URLs are not supported; download a model through an approved source and pass its local path"
        );
    }

    let path = if looks_like_path(model) {
        PathBuf::from(model)
    } else {
        validate_model_name(model)?;
        default_model_dir().join(format!("ggml-{model}.bin"))
    };

    let metadata = fs::metadata(&path).with_context(|| {
        if looks_like_path(model) {
            format!("model file does not exist or cannot be read: {}", path.display())
        } else {
            format!(
                "model `{model}` was not found at {}. Subforge does not download models; place ggml-{model}.bin there, set SUBFORGE_MODEL_DIR, or pass --model /path/to/ggml-{model}.bin",
                path.display()
            )
        }
    })?;

    if !metadata.is_file() {
        bail!("model path is not a regular file: {}", path.display());
    }

    Ok(path)
}

fn looks_like_path(model: &str) -> bool {
    let path = Path::new(model);
    path.is_absolute()
        || model.contains('/')
        || model.contains('\\')
        || model.ends_with(".bin")
        || model.ends_with(".gguf")
}

fn validate_model_name(model: &str) -> Result<()> {
    if model.is_empty()
        || !model.bytes().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, b'.' | b'_' | b'-')
        })
    {
        bail!(
            "model name must contain only letters, numbers, dots, underscores, or hyphens; pass a local path for another location"
        );
    }

    Ok(())
}

pub fn default_model_dir() -> PathBuf {
    if let Some(directory) = env::var_os("SUBFORGE_MODEL_DIR") {
        return PathBuf::from(directory);
    }

    #[cfg(target_os = "windows")]
    {
        return env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("AppData\\Local"))
            })
            .unwrap_or_else(|| PathBuf::from("."))
            .join("subforge")
            .join("models");
    }

    #[cfg(target_os = "macos")]
    {
        return home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Library")
            .join("Application Support")
            .join("subforge")
            .join("models");
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        return env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home_dir().map(|home| home.join(".local").join("share")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("subforge")
            .join("models");
    }

    #[allow(unreachable_code)]
    PathBuf::from(".").join("subforge").join("models")
}

#[cfg(any(target_os = "macos", all(unix, not(target_os = "macos"))))]
fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}
