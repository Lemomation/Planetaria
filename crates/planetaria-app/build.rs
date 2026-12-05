fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rerun-if-changed=../../assets/planetaria.ico");
        let mut res = winres::WindowsResource::new();
        res.set_icon("../../assets/planetaria.ico");
        if let Err(e) = res.compile() {
            println!("cargo:warning=winres icon embed warning: {e}");
        }
    }
}
