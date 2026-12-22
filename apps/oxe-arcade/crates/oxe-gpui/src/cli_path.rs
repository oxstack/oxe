//! Per-user Terminal integration. Never replace a user's own executable or profile link.
use crate::client::Result;
use std::{
    fs,
    io::{ErrorKind, Write},
    os::unix::fs::{MetadataExt, symlink},
    path::{Path, PathBuf},
};

const BUNDLE: &str = "OXE Arcade.app/Contents/MacOS/oxe";
const BLOCK: &str = r#"# >>> OXE Arcade PATH >>>
case ":${PATH:-}:" in
    *:"$HOME/.local/bin":*) ;;
    *) export PATH="$HOME/.local/bin${PATH:+:$PATH}" ;;
esac
# <<< OXE Arcade PATH <<<
"#;

fn home() -> Result<PathBuf> {
    std::env::home_dir()
        .filter(|p| p.is_absolute())
        .ok_or_else(|| "Home directory unavailable".into())
}

pub fn installed() -> bool {
    home().is_ok_and(|dir| {
        std::env::current_exe()
            .is_ok_and(|exe| managed(&dir.join(".local/bin/oxe"), &exe.with_file_name("oxe")))
    })
}

fn managed(link: &Path, exe: &Path) -> bool {
    fs::read_link(link).is_ok_and(|target| target == exe)
}

pub fn change(enable: bool) -> Result<()> {
    let home = home()?;
    let exe = std::env::current_exe()?.with_file_name("oxe");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path).any(|p| p == home.join(".local/bin"));
    configure(&home, &exe, enable, on_path)
}

fn configure(home: &Path, exe: &Path, enable: bool, on_path: bool) -> Result<()> {
    let bin = home.join(".local/bin");
    let link = bin.join("oxe");
    if enable && !exe.is_file() {
        return Err("The bundled oxe command is missing.".into());
    }
    if enable
        && cfg!(target_os = "macos")
        && (!exe.ends_with(BUNDLE) || exe.starts_with("/Volumes"))
    {
        return Err("Move OXE Arcade.app to Applications first.".into());
    }
    let exists = match link.symlink_metadata() {
        Ok(_) if managed(&link, exe) => true,
        Ok(_) if enable => {
            return Err("An existing ~/.local/bin/oxe belongs to another installation.".into());
        }
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::NotFound => false,
        Err(e) => return Err(e.into()),
    };
    // Validate both profiles before changing either. Strip only our exact block.
    let mut edits = vec![];
    for name in [".zprofile", ".bash_profile"] {
        if cfg!(target_os = "linux") {
            break;
        }
        if enable && on_path {
            break;
        }
        let path = home.join(name);
        let (old, permissions) = match path.symlink_metadata() {
            Ok(m) if m.is_file() && m.nlink() == 1 && m.len() <= 1 << 20 => {
                (fs::read_to_string(&path)?, Some(m.permissions()))
            }
            Ok(_) => {
                return Err(
                    format!("Cannot safely edit {name}. Check its file type and size.").into(),
                );
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if name == ".bash_profile" || !enable {
                    continue;
                }
                (String::new(), None)
            }
            Err(e) => return Err(e.into()),
        };
        let mut new = old.clone();
        if let Some(i) = old
            .find(BLOCK)
            .filter(|&i| i == 0 || old[..i].ends_with('\n'))
        {
            if enable {
                continue;
            }
            new.replace_range(i..i + BLOCK.len(), "");
        } else if enable {
            if old.contains(">>> OXE Arcade PATH >>>") || old.contains("<<< OXE Arcade PATH <<<") {
                return Err(format!("Check the edited OXE Arcade block in {name}.").into());
            }
            if old.is_empty() || old.ends_with('\n') {
                new.push_str(BLOCK);
            } else {
                new.insert_str(0, BLOCK);
            }
        } else {
            continue;
        }
        let mut tmp = tempfile::NamedTempFile::new_in(home)?;
        tmp.write_all(new.as_bytes())?;
        if let Some(mode) = permissions {
            tmp.as_file().set_permissions(mode)?;
        }
        edits.push((tmp, path, old));
    }
    if enable {
        fs::create_dir_all(&bin)?;
        if !exists {
            symlink(exe, &link)?;
        } else if fs::read_link(&link)? != exe {
            return Err("Remove the previous Arcade command first.".into());
        }
    }
    for (tmp, path, old) in edits {
        if path.try_exists()? {
            if !path.symlink_metadata()?.is_file() || fs::read_to_string(&path)? != old {
                return Err("Shell profile changed. Please try again.".into());
            }
            tmp.persist(path)?;
        } else {
            tmp.persist_noclobber(path)?;
        }
    }
    if !enable && exists && managed(&link, exe) {
        fs::remove_file(link)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uninstall_preserves_another_arcade_bundle() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let link = home.join(".local/bin/oxe");
        let other = home.join("Other").join(BUNDLE);
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        symlink(&other, &link).unwrap();
        configure(home, &home.join(BUNDLE), false, true).unwrap();
        assert_eq!(fs::read_link(link).unwrap(), other);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_sibling_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let exe = home.join("bundle/bin/oxe");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        configure(home, &exe, true, false).unwrap();
        assert!(managed(&link, &exe));
        assert!(!home.join(".zprofile").exists());
        configure(home, &exe, false, false).unwrap();
        assert!(!link.is_symlink());
    }
    #[cfg(target_os = "macos")]
    #[test]
    fn terminal_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let exe = home.join(BUNDLE);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        let profiles = [
            (".zprofile", "export Z=1\n"),
            (".bash_profile", "alias b=true"),
        ];
        for (name, body) in profiles {
            fs::write(home.join(name), body).unwrap();
        }
        for _ in 0..2 {
            configure(home, &exe, true, false).unwrap();
        }
        assert_eq!(fs::read_link(&link).unwrap(), exe);
        for (shell, profile) in [("/bin/zsh", ".zprofile"), ("/bin/bash", ".bash_profile")] {
            let out = std::process::Command::new(shell)
                .env_clear()
                .env("HOME", home)
                .env("PATH", "/usr/bin")
                .args([
                    "-c",
                    r#". "./$1"; . "./$1"; printf %s "$PATH""#,
                    "test",
                    profile,
                ])
                .current_dir(home)
                .output()
                .unwrap();
            assert!(out.status.success());
            assert_eq!(
                String::from_utf8(out.stdout).unwrap(),
                format!("{}/.local/bin:/usr/bin", home.display())
            );
        }
        for (name, _) in profiles {
            assert_eq!(
                fs::read_to_string(home.join(name))
                    .unwrap()
                    .matches(BLOCK)
                    .count(),
                1
            );
        }
        for _ in 0..2 {
            configure(home, &exe, false, true).unwrap();
        }
        assert!(!link.is_symlink());
        for (name, body) in profiles {
            assert_eq!(fs::read_to_string(home.join(name)).unwrap(), body);
        }
    }
    #[test]
    fn leaves_other_installations_and_profiles_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let exe = home.join(BUNDLE);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        configure(home, &exe, true, true).unwrap();
        assert!(!home.join(".zprofile").exists());
        configure(home, &exe, false, true).unwrap();
        symlink("/another/oxe", &link).unwrap();
        assert!(configure(home, &exe, true, false).is_err());
        configure(home, &exe, false, false).unwrap();
        assert_eq!(fs::read_link(&link).unwrap(), Path::new("/another/oxe"));
        fs::remove_file(link).unwrap();
        symlink(&exe, home.join(".bash_profile")).unwrap();
        assert_eq!(
            configure(home, &exe, true, false).is_err(),
            cfg!(target_os = "macos")
        );
        assert!(!home.join(".zprofile").exists());
    }
}
