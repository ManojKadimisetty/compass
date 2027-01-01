// Compass Desktop: a window around the Compass website, with the model and knowledge carried inside the app,
// so it runs offline. Nothing is sent anywhere except the search words in Online mode, as on the website.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .run(tauri::generate_context!())
        .expect("Compass could not start");
}
